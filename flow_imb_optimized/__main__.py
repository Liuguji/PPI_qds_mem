"""Print the resolved configuration. This command never starts a simulation."""
import argparse
import json
from dataclasses import fields

from .optimization import OptimizationOptions, RHS_BACKENDS


def main(argv=None):
    parser = argparse.ArgumentParser(description='查看优化配置；不会启动计算。')
    parser.add_argument('--optimizations', choices=('on', 'off'), default='on')
    parser.add_argument('--disable', action='append', default=[],
                        choices=[field.name for field in fields(OptimizationOptions)])
    parser.add_argument('--enable', action='append', default=[],
                        choices=[field.name for field in fields(OptimizationOptions)])
    parser.add_argument('--solver', choices=('dopri5', 'rk4'), default='dopri5')
    parser.add_argument('--error-control', choices=('hamiltonian', 'joint'), default='hamiltonian')
    parser.add_argument('--rhs-backend', choices=RHS_BACKENDS)
    parser.add_argument('--ode-backend', choices=('standard', 'lowmem'))
    args = parser.parse_args(argv)
    changes = dict.fromkeys(args.disable, False)
    changes.update(dict.fromkeys(args.enable, True))
    try:
        config = OptimizationOptions.from_value(args.optimizations == 'on').with_overrides(**changes)
        rhs, ode = config.resolve_backends(args.rhs_backend, args.ode_backend, args.solver)
        if ode == 'lowmem' and args.solver != 'dopri5':
            raise ValueError('lowmem requires dopri5')
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(will_run=False, solver=args.solver, ode_error_control=args.error_control,
        rhs_backend=rhs, ode_backend=ode, optimization_config=config.to_dict(),
        optimization_effective=config.effective(rhs, ode, args.error_control)), indent=2))


if __name__ == '__main__':
    main()
