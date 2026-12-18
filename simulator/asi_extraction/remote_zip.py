import io, urllib.request, zipfile, time, json, pathlib
BASE='https://tre-clusterdata.oss-cn-hangzhou.aliyuncs.com/cluster-trace-gpu-v2026/data/'
class HTTPRange(io.RawIOBase):
 def __init__(self,url,size): self.url=url;self.size=size;self.pos=0;self.transferred=0
 def seekable(self):return True
 def readable(self):return True
 def tell(self):return self.pos
 def seek(self,offset,whence=0):
  self.pos=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
  return self.pos
 def read(self,n=-1):
  n=min(self.size-self.pos,n if n>=0 else self.size)
  if n<=0:return b''
  start=self.pos;end=start+n-1
  for attempt in range(4):
   try:
    req=urllib.request.Request(self.url,headers={'Range':f'bytes={start}-{end}'})
    with urllib.request.urlopen(req,timeout=90) as r:
     if r.status!=206 or r.headers.get('Content-Range','').split('/')[0]!=f'bytes {start}-{end}':raise RuntimeError('Unexpected range response')
     data=r.read(n+1)
    if len(data)!=n:raise IOError(f'Incomplete range {len(data)}/{n}')
    self.pos+=n;self.transferred+=n;return data
   except Exception:
    if attempt==3:raise
    time.sleep(1+attempt)
def open_zip(table,size):
 f=HTTPRange(BASE+f'asi_opensource_{table}.zip',size)
 return zipfile.ZipFile(f),f
if __name__=='__main__':
 for table,size in [('pod_hourly',351803513445),('server_hourly',3080121387)]:
  z,f=open_zip(table,size)
  items=[{'name':i.filename,'size':i.file_size,'compressed':i.compress_size,'offset':i.header_offset,'crc':i.CRC} for i in z.infolist()]
  pathlib.Path(f'alibaba_work/{table}_index.json').write_text(json.dumps(items))
  print(table,len(items),items[:3],flush=True)
  for day in [0,1,92,184]:
   a=[i for i in items if f'/day={day}/' in i['name'] and i['name'].endswith('.parquet')]
   print(day,len(a),sum(i['compressed'] for i in a),flush=True)
