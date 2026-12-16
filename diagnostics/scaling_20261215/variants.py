"""Temporary controls for packet submission, loaded only by the benchmark."""
import sys
from pathlib import Path

def select(option):
    from flow_imb_optimized import forward_eta as f, eta_pipeline as r
    import torch
    modes=set(option.split('+'))
    assert modes <= {'packed','send','priority','rhigh','peers','defer','recompute'}
    if 'recompute' in modes:
        sys.path.insert(0,str(Path(__file__).parent/'recompute'))
        import recompute_graph
        recompute_graph.install()
    if 'packed' in modes:
        sys.path.insert(0,str(Path(__file__).parent/'complex'))
        import complex_replay
        complex_replay.install()
    if 'rhigh' in modes:
        init=r.ReverseEtaBroadcast.__init__
        def new_init(self,*args,**kwargs):
            init(self,*args,**kwargs)
            self.producer=torch.cuda.Stream(device=self.devices[0],priority=-1)
        r.ReverseEtaBroadcast.__init__=new_init
    if 'send' in modes:
        for cls,attr in ((f.ForwardEtaBroadcast,'send'),(r.ReverseEtaBroadcast,'send_stream')):
            orig=cls._send
            def distinct(self,rank,payload,ready,_orig=orig,_attr=attr):
                if not hasattr(self,'peer_send'):
                    self.peer_send=[torch.cuda.Stream(device=self.devices[0]) for _ in self.devices]
                setattr(self,_attr,self.peer_send[rank])
                return _orig(self,rank,payload,ready)
            cls._send=distinct
    if modes.intersection(('peers','defer')):
        def emit(self,payload,flags,final):
            ready=self.producer.record_event()
            futures=[]
            self.pending.append(futures)
            self.metrics['peak_pending_packets']=max(self.metrics['peak_pending_packets'],len(self.pending))
            order=[*range(1,len(self.devices)),0]
            def submit(rank,local,available):
                futures.append(self.o_workers[rank].submit(self._consume,rank,local,available,flags,final))
            deferred=[]
            for rank in order:
                local,available=self._send(rank,payload,ready)
                if 'defer' in modes:
                    deferred.append((rank,local,available))
                else:
                    submit(rank,local,available)
            for args in deferred:
                submit(*args)
            self.metrics['packets']+=1
            self.metrics['accepted_trials']+=sum(flags)
            self.metrics['rejected_trials']+=len(flags)-sum(flags)
            self.metrics['d2d_bytes']+=(len(futures)-1)*sum(v.numel()*v.element_size() for v in payload)
            self._wait_packets(self.depth-1)
        f.ForwardEtaBroadcast._emit=emit
