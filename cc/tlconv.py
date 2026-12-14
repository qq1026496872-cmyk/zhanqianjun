import json,sys
t=json.load(open(sys.argv[1]))
subs=[s for l in t['lines'] for s in l['subs']]
for i,s in enumerate(subs):
    s['on']=s['start']; s['next_on']=subs[i+1]['start'] if i+1<len(subs) and subs[i+1]['start']-s['end']<0.6 else s['end']+0.35
json.dump(t,open(sys.argv[2],'w'),ensure_ascii=False,indent=1)
