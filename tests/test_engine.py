import asyncio
import numpy as np
import pytest
from engine import Engine
class Sum:
 def predict(self,x):return x.sum(axis=1)
class Fail:
 def predict(self,x):raise ValueError('bad model')
def test_batch_and_cache():
 async def run():
  async with Engine({'v1':Sum()},batch_size=4,wait_ms=2) as e:
   p=await asyncio.gather(*(e.predict([i,1]) for i in range(8)));assert p==list(range(1,9));assert e.stats['batches']==2;assert await e.predict([0,1])==1;assert e.stats['cache_hits']==1
 asyncio.run(run())
def test_version_and_errors():
 async def run():
  async with Engine({'v1':Sum(),'bad':Fail()}) as e:
   with pytest.raises(ValueError):await e.predict([1],version='bad')
   with pytest.raises(ValueError):await e.predict([float('nan')])
   with pytest.raises(ValueError):await e.predict([1],version='missing')
   assert await e.predict([2])==2
 asyncio.run(run())
def test_backpressure():
 async def run():
  async with Engine({'v1':Sum()},max_pending=1,wait_ms=20) as e:
   task=asyncio.create_task(e.predict([1]));await asyncio.sleep(0)
   with pytest.raises(RuntimeError):await e.predict([2])
   assert await task==1
 asyncio.run(run())
def test_cancel_and_close():
 async def run():
  async with Engine({'v1':Sum()},wait_ms=10) as e:
   task=asyncio.create_task(e.predict([1]));await asyncio.sleep(0);task.cancel()
   with pytest.raises(asyncio.CancelledError):await task
   assert await e.predict([2])==2
  with pytest.raises(RuntimeError):await e.predict([1])
 asyncio.run(run())
