import concurrent.futures as cf, json,sys,time,urllib.request
label=sys.argv[1]
def ask(name,k,temp,prompt,limit=48):
    body=dict(prompt=prompt,top_k=k,temperature=temp,seed=42,top_p=.95,max_tokens=limit)
    start=time.monotonic()
    with urllib.request.urlopen('http://127.0.0.1:8080/v1/completions',json.dumps(body).encode(),timeout=60) as f:
        result=json.load(f)
    sec=time.monotonic()-start
    t=result['choices'][0]['text']
    n=result['usage']['completion_tokens']
    open(label+'-'+name+'.out','w').write(t)
    print(name,n,round(sec,3),round(n/sec,2),flush=True)
p="Write a Python function to merge two sorted lists.\n\ndef merge(left, right):\n"
q="alpha beta gamma delta epsilon zeta eta theta\n"*6
ask('warm',64,1,p,4)
for j in range(3): ask('sample'+str(j),64,1,p)
ask('greedy',64,0,p)
ask('repeat',64,0,q,96)
ask('repeatT',64,.7,q,96)
with cf.ThreadPoolExecutor(2) as pool:
    for i,params in enumerate([[(64,0),(64,0)],[(64,0),(32,.8)],[(64,.9),(256,.8)]]):
        tasks=[pool.submit(ask,'pair%d-%d'%(i,j),k,t,[p,q][j]) for j,(k,t) in enumerate(params)]
        for x in tasks:x.result()
