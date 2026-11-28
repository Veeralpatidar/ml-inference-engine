"""Single-process async priority inference engine with bounded pending work."""
import asyncio, itertools, time, hashlib
from collections import OrderedDict
from dataclasses import dataclass
import numpy as np

@dataclass
class Request:
    x: np.ndarray
    version: str
    key: tuple
    future: asyncio.Future
    start: float

class Engine:
    def __init__(self,models,batch_size=16,wait_ms=3,max_pending=256,cache_size=128):
        if min(batch_size,max_pending)<1 or wait_ms<0 or cache_size<0 or not models:raise ValueError('invalid configuration')
        self.models=dict(models);self.batch_size=batch_size;self.wait=wait_ms/1000;self.max_pending=max_pending;self.cache_size=cache_size
        self.queue=asyncio.PriorityQueue();self.counter=itertools.count();self.cache=OrderedDict();self.worker=None;self.closed=False;self.pending=0;self.stats={'batches':0,'model_rows':0,'cache_hits':0,'requests':0,'rejected':0};self.latencies=[]
    async def __aenter__(self):
        if self.worker or self.closed:raise RuntimeError('engine already started or closed')
        self.worker=asyncio.create_task(self._work());return self
    async def __aexit__(self,*_):await self.close()
    async def close(self):
        if self.closed:return
        self.closed=True
        if self.worker:
            await self.queue.join();self.worker.cancel();await asyncio.gather(self.worker,return_exceptions=True)
    async def predict(self,x,version='v1',priority=0):
        if self.closed or not self.worker:raise RuntimeError('engine not running')
        if version not in self.models:raise ValueError('unknown model version')
        a=np.asarray(x,dtype=np.float64)
        if a.ndim!=1 or not a.size or not np.isfinite(a).all():raise ValueError('expected finite 1D input')
        if not isinstance(priority,int):raise ValueError('priority must be integer')
        a=a.copy();key=(version,a.shape,hashlib.sha256(a.tobytes()).digest());start=time.perf_counter();self.stats['requests']+=1
        if key in self.cache:
            self.stats['cache_hits']+=1;self.cache.move_to_end(key);return self.cache[key]
        if self.pending>=self.max_pending:self.stats['rejected']+=1;raise RuntimeError('queue capacity exceeded')
        future=asyncio.get_running_loop().create_future();self.pending+=1
        self.queue.put_nowait((priority,next(self.counter),Request(a,version,key,future,start)))
        return await future
    async def _work(self):
        while True:
            _,_,first=await self.queue.get();batch=[first];deadline=asyncio.get_running_loop().time()+self.wait
            while len(batch)<self.batch_size:
                try:
                    if not self.queue.empty():item=self.queue.get_nowait()
                    else:
                        remaining=deadline-asyncio.get_running_loop().time()
                        if remaining<=0:break
                        item=await asyncio.wait_for(self.queue.get(),remaining)
                    batch.append(item[2])
                except asyncio.TimeoutError:break
            groups={}
            for r in batch:
                if not r.future.cancelled():groups.setdefault((r.version,r.x.shape),[]).append(r)
            try:
                for (version,_),group in groups.items():
                    try:
                        x=np.stack([r.x for r in group]);self.stats['batches']+=1;self.stats['model_rows']+=len(group)
                        outputs=await asyncio.to_thread(self.models[version].predict,x)
                        if len(outputs)!=len(group):raise ValueError('incorrect output length')
                        for r,y in zip(group,outputs):
                            value=np.asarray(y).item()
                            if self.cache_size:
                                self.cache[r.key]=value;self.cache.move_to_end(r.key)
                                if len(self.cache)>self.cache_size:self.cache.popitem(last=False)
                            if not r.future.done():r.future.set_result(value);self.latencies.append((time.perf_counter()-r.start)*1000)
                    except Exception as exc:
                        for r in group:
                            if not r.future.done():r.future.set_exception(exc)
            finally:
                for r in batch:
                    self.pending-=1;self.queue.task_done()
