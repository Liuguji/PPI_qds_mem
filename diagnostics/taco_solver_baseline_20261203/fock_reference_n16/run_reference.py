"""GPU complex128 exponential action in the fixed-occupancy Fock sector."""
import argparse
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tensor_sha(t):
    return hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()


def make_sector(h2, h4, trusted):
    n = h2.shape[0]
    particles = (n + 1) // 2
    basis = [sum(1 << i for i in occupied) for occupied in combinations(range(n), particles)]
    location = {s:k for k,s in enumerate(basis)}
    zero_based_even = sum(1 << i for i in range(0, n, 2))
    size, device = len(basis), h2.device
    b = torch.tensor(basis, dtype=torch.int64, device=device)
    sites = torch.arange(n, device=device)
    occ = ((b[:,None] >> sites) & 1).double()
    # Use the checked fermion-index mapping for normal-ordered H4. This sparse
    # constructor admits precisely the physical diagonal pair interaction.
    pair_indices, v = trusted.pair_interaction(h4.double())
    v_off = v - torch.diag(torch.diag(v))
    assert torch.count_nonzero(v_off).item() == 0
    pp = torch.tensor(pair_indices, dtype=torch.long, device=device)
    diagonal = occ @ torch.diag(h2).double() + (occ[:,pp[:,0]] * occ[:,pp[:,1]]) @ torch.diag(v)
    hopping = h2 - torch.diag(torch.diag(h2))
    bonds = torch.nonzero(hopping).cpu().tolist()
    dest, src, hop_id, signs = [], [], [], []
    for m, (i, j) in enumerate(bonds):
        for col, state in enumerate(basis):
            next_state, sign = trusted.apply_indices(state, [(j, False), (i, True)])
            if sign:
                src.append(col)
                dest.append(location[next_state])
                hop_id.append(m)
                signs.append(sign)
    grid = torch.arange(size, device=device)
    idx = lambda x: torch.as_tensor(x,dtype=torch.long,device=device)
    key = idx(bonds)
    off_values = h2[key[:,0],key[:,1]].double()[idx(hop_id)] * idx(signs)
    indices = torch.stack((torch.cat((grid,idx(dest))),torch.cat((grid,idx(src)))))
    coo = torch.sparse_coo_tensor(indices, torch.cat((diagonal,off_values)), (size,size)).coalesce()
    transpose = coo.t().coalesce()
    assert torch.equal(coo.indices(), transpose.indices()) and torch.equal(coo.values(), transpose.values())
    # Gershgorin bounds since this number-sector Hamiltonian is real symmetric.
    radius = torch.zeros_like(diagonal)
    radius.scatter_add_(0,idx(dest),off_values.abs())
    low, high = (diagonal-radius).min().item(), (diagonal+radius).max().item()
    center = (high+low)/2
    shifted = torch.sparse_coo_tensor(indices, torch.cat((diagonal-center,off_values)), (size,size)).coalesce()
    h = shifted.to(torch.complex128).to_sparse_csr()
    initial = torch.zeros((size,1),dtype=torch.complex128,device=device)
    initial[location[zero_based_even]] = 1
    return coo, h, initial, occ, center, (high-low)/2, dict(
        n=n,particles=particles,sector_dimension=size,basis_order='lexicographic occupied site tuple',
        occupied_sites=list(range(0,n,2)),source_basis_index=location[zero_based_even],
        csr_nnz=coo._nnz(),diagonal_min=diagonal.min().item(),diagonal_max=diagonal.max().item(),
        gershgorin=[low,high],sector_matrix_exactly_hermitian=True)


def evolve(h, psi0, center, radius, t, alpha_bound, degree):
    """Restarted Taylor action of exp(-iHt), after a scalar spectral shift."""
    steps = max(1,math.ceil(abs(t)*radius/alpha_bound))
    dt = t/steps
    alpha = abs(dt)*radius
    local_bound = math.exp(alpha) * alpha**(degree+1)/math.factorial(degree+1)
    start=time.perf_counter()
    psi=psi0.clone()
    for _ in range(steps):
        term=psi
        total=psi.clone()
        for k in range(1,degree+1):
            term = torch.sparse.mm(h,term).mul_(-1j*dt/k)
            total.add_(term)
        psi=total
    psi *= complex(math.cos(center*t),-math.sin(center*t))
    torch.cuda.synchronize()
    return psi, dict(time=t,degree=degree,restarts=steps,alpha_bound=alpha_bound,alpha=alpha,
                     truncation_bound_exact_arithmetic=math.expm1(steps*math.log1p(local_bound)),
                     elapsed_s=time.perf_counter()-start)


def measure(psi, occ, h, center, psi0):
    p=psi.abs().square().flatten()
    density=p@occ
    n=occ.shape[1]
    weight=(1 - 2*(torch.arange(n,device=p.device)%2)).double()*(2/n)
    expected_energy=(psi.flatten().conj() @ torch.sparse.mm(h,psi).flatten()).real + center*p.sum()
    initial_energy=(psi0.flatten().conj() @ torch.sparse.mm(h,psi0).flatten()).real + center
    result=dict(density=density.cpu().tolist(),imbalance=(density@weight).item(),
                probability_sum=p.sum().item(),norm2_error=abs(p.sum().item()-1),
                particle_sum=density.sum().item(),particle_sum_error=abs(density.sum().item()-(n+1)//2),
                initial_energy=initial_energy.item(),energy=expected_energy.item(),
                energy_abs_error=abs(expected_energy.item()-initial_energy.item()))
    assert result['norm2_error']<2e-11 and result['particle_sum_error']<2e-10
    assert result['energy_abs_error']<1e-8
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',required=True,type=Path)
    parser.add_argument('--trusted', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--archive',required=True,type=Path)
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    sys.path[:0]=[str(args.project.resolve()),str(args.trusted.resolve())]
    import gpu_fock_reference as trusted
    from flow_imb_optimized.memory_pipeline_devices import build_gpu_hamiltonian
    from flow_imb_optimized.operators import _memory_batch_cdw_contribution
    args.output.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.device_count()==1
    conf=json.loads(args.config.read_text())
    params=conf['hamiltonian']
    assert conf['settings']['t_val']==10. and conf['n']==16
    assert params==dict(dim=2,d=1.,J=1.,delta=.1,dis_type='linear',seed=42)
    source_files=['flow_imb_optimized/memory_pipeline_devices.py','flow_imb_optimized/operators.py']
    for name in source_files:
        assert conf['sources'][name] == sha(args.project/name)
    report=dict(device=torch.cuda.get_device_name(0),uuid=os.getenv('CUDA_VISIBLE_DEVICES'),
                torch=torch.__version__,cuda=torch.version.cuda,python=platform.python_version(),
                runner_sha256=sha(Path(__file__)),production_sources={p:sha(args.project/p) for p in source_files},
                archived_mapping_sha256=sha(Path(trusted.__file__)),common_config_sha256=sha(args.config),
                parameters=params,runs={})
    for n in (4,9,16):
        h2,h4,meta=build_gpu_hamiltonian(n,params,'cuda:0')
        q2,q4=trusted.initial_model(n,params['delta'])
        assert torch.equal(h2,q2) and torch.equal(h4,q4)
        h0=make_sector(h2,h4,trusted)
        coo,h,initial,occ,center,radius,descriptor=h0
        descriptor.update(initial_h2_sha256=tensor_sha(h2),initial_h4_sha256=tensor_sha(h4),
                          model_exactly_matches_archived_cuda_builder=True,meta=meta)
        # Apply the production number-operator measurement to the same initial state.
        ids=torch.arange(n,device=h2.device)
        o2=torch.zeros((n,n,n),device=h2.device)
        o2[ids,ids,ids]=1.
        d0,i0=_memory_batch_cdw_contribution(o2,torch.zeros((n,n,n,n,n),device=h2.device),ids)
        init_meas=measure(initial,occ,h,center,initial)
        assert torch.equal(d0.double(),torch.tensor(init_meas['density'],device=h2.device,dtype=torch.float64))
        assert abs(i0.item()-init_meas['imbalance'])<1e-7
        descriptor['t0_production_density_and_cdw_verified']=True
        if n<=9:
            # Existing CUDA full eigendecomposition of this model, independent
            # of the sparse action and independent of the new matrix assembly.
            archive=args.archive/f'n{n}_reference_fp64_dynamics.npz'
            by_time=np.load(archive)
            t_idx=int(np.flatnonzero(by_time['times']==10.)[0])
            basis,mat=trusted.sector_matrix(h2,h4,(n+1)//2)
            assert basis.index(sum(1 << i for i in range(0,n,2))) == descriptor['source_basis_index']
            err_mat=(mat-coo.to_dense()).abs().max().item()
            assert err_mat<1e-13
            psi,stats=evolve(h,initial,center,radius,10.,2.,32)
            sol=measure(psi,occ,h,center,initial)
            err_den=float(np.max(np.abs(np.asarray(sol['density'])-by_time['exact_density'][t_idx])))
            err_imb=float(abs(sol['imbalance']-by_time['exact_imbalance'][t_idx]))
            assert err_den<2e-12 and err_imb<2e-12
            descriptor.update(archive_sha256=sha(archive),max_matrix_error_vs_trusted_gpu=err_mat,
                              max_density_error_vs_archived_full_eigh=err_den,
                              imbalance_error_vs_archived_full_eigh=err_imb,schedule=stats,observables=sol)
        else:
            runs,states=[],[]
            for a,m in ((4.,32),(2.,32),(2.,40)):
                psi,stats=evolve(h,initial,center,radius,10.,a,m)
                states.append(psi)
                runs.append(dict(schedule=stats,observables=measure(psi,occ,h,center,initial)))
            refinement=[]
            for x,y in zip(range(len(runs)-1),range(1,len(runs))):
                dmax=float(np.max(np.abs(np.array(runs[x]['observables']['density'])-np.array(runs[y]['observables']['density']))))
                imax=abs(runs[x]['observables']['imbalance']-runs[y]['observables']['imbalance'])
                normdiff=torch.linalg.vector_norm(states[x]-states[y]).item()
                assert dmax<1e-11 and imax<1e-11 and normdiff<1e-10
                refinement.append(dict(pair=[x,y],max_density_diff=dmax,imbalance_diff=imax,state_l2_diff=normdiff))
            descriptor.update(schedules=runs,refinement=refinement,reported_schedule_index=2)
        report['runs'][str(n)]=descriptor
        (args.output/'reference.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(n,descriptor['sector_dimension'],flush=True)


if __name__=='__main__':
    main()
