import asyncio,json,argparse
from model import train
from engine import Engine
async def main():
 p=argparse.ArgumentParser();p.add_argument('--requests',type=int,default=32);a=p.parse_args();m,x,y=train();n=min(a.requests,len(x))
 if n<1:raise ValueError('requests must be positive')
 async with Engine({'v1':m},max_pending=n) as e:
  pred=await asyncio.gather(*(e.predict(row) for row in x[:n]));print(json.dumps({'predictions':pred,'actual':y[:n].tolist(),'stats':e.stats},indent=2))
if __name__=='__main__':asyncio.run(main())
