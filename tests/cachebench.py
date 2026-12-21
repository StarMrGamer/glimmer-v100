import time,json,urllib.request,sys,concurrent.futures
def call(name,prompt):
    t=time.monotonic()
    body=dict(prompt=prompt,temperature=0,max_tokens=1)
    with urllib.request.urlopen('http://localhost:8080/v1/completions',json.dumps(body).encode(),timeout=90) as f:
        data=json.load(f)
    print(name, data['usage']['prompt_tokens'],round(time.monotonic()-t,3),flush=True)
    open(sys.argv[1]+'-'+name+'.txt','w').write(data['choices'][0]['text'])
a="River "+'The answer to this question is a plain integer. '*40
b="Library "+'On a quiet day the librarian opened the door. '*40
for i in range(6):call('alt'+str(i),(a,b)[i%2]+'\nQuestion '+str(i)+': What is two plus two?')
with concurrent.futures.ThreadPoolExecutor(2) as pool:
    x=pool.submit(call,'long','Castle '+'In the garden there were five apple trees. '*140)
    time.sleep(.12)
    call('short','Ocean waves are')
    x.result()
