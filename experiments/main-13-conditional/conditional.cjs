'use strict';
// Saved results provide priors; current-race signals must be supplied separately.
const boats=[1,2,3,4,5,6];
const triples=boats.flatMap(a=>boats.filter(b=>b!==a).flatMap(b=>boats.filter(c=>c!==a&&c!==b).map(c=>''+a+b+c)));
const id=new Map(triples.map((s,i)=>[s,i]));
const valid=s=>typeof s==='string'&&id.has(s.replaceAll('-',''));
const norm=a=>{const n=a.reduce((s,x)=>s+x,0);if(!(n>0))throw Error('empty weights');return a.map(x=>x/n)};
function counts(){return {n:0,trip:new Float64Array(120),pos:new Float64Array(18)};}
function add(t,c){t.n++;t.trip[id.get(c)]++;for(let i=0;i<3;i++)t.pos[6*i+Number(c[i])-1]++;}
function train(rows,cutoff){
 const global=counts(),venue={},contexts={};
 for(const r of rows){
   if(!(r.day<cutoff)||!valid(r.result))continue;
   const c=r.result.replaceAll('-','');add(global,c);add(venue[r.jcd]??=counts(),c);
   if(r.context) add(contexts[r.jcd+'/'+r.context]??=counts(),c);
 }
 if(!global.n)throw Error('no training');
 const mix=(v,k,globalK)=>v.n?(v.trip.map((x,i)=>(x+k*(global.trip[i]+globalK/120)/(global.n+globalK))/(v.n+k))):
                          global.trip.map(x=>(x+globalK/120)/(global.n+globalK));
 const venues=Object.fromEntries(Object.entries(venue).map(([k,v])=>[k,Array.from(mix(v,1800,120))]));
 const groups=Object.fromEntries(Object.entries(contexts).map(([k,v])=>[k,Array.from(v.trip,(x,i)=>(x+1600*venues[k.split('/')[0]][i])/(v.n+1600))]));
 return {n:global.n,cutoff,global:Array.from(mix(global,0,120)),venues,groups};
}
function marginals(p){
 const out=Array.from({length:3},()=>Array(6).fill(0));
 triples.forEach((t,i)=>{for(let z=0;z<3;z++)out[z][+t[z]-1]+=p[i];});
 return out;
}
function shape(p){const first={},pair={};
 triples.forEach((t,i)=>{first[t[0]]=(first[t[0]]??0)+p[i];pair[t.slice(0,2)]=(pair[t.slice(0,2)]??0)+p[i];});
 return {first,pair};}
function freestanding(first,s,t){
 return triples.map(([a,b,c])=>first[+a-1]*s[+b-1]/(1-s[+a-1])*t[+c-1]/(1-t[+a-1]-t[+b-1]));
}
function conditional(model,r,{market=0,correction=1,firstWeight=1}={}){
 if(r.day<model.cutoff)throw Error('historical lookahead');
 const prior=model.groups?.[r.jcd+'/'+r.context]??model.venues[r.jcd]??model.global;
 const hist=shape(prior), mp=marginals(prior);
 const first=r.win_probs?norm(r.win_probs):mp[0];
 const odds=r.odds?norm(r.odds.map(v=>1/v)):null;
 if(market&&!odds)throw Error('missing odds');
 const oddsShape=odds?shape(odds):null, second={},third={};
 const blend=(x,y,w)=>Math.pow(x,1-w)*Math.pow(y,w);
 const fp=norm(first.map((x,i)=>blend(x,mp[0][i],1-firstWeight)));
 for(const a of boats){
   const known=boats.filter(b=>b!==a);
   const sb=known.map(b=>{
     const pair=''+a+b;
     const n=mp[1][b-1]/(1-mp[1][a-1]);
     const p=hist.pair[pair]/hist.first[a];
     const q=oddsShape?oddsShape.pair[pair]/oddsShape.first[a]:n;
     return blend(blend(n,p,correction),q,market);
   });
   norm(sb).forEach((x,i)=>second[''+a+known[i]]=x);
   for(const b of known){
     const prefix=''+a+b, remaining=known.filter(c=>c!==b);
     const tc=remaining.map(c=>{
       const key=prefix+c,i=id.get(key);
       const n=mp[2][c-1]/(1-mp[2][a-1]-mp[2][b-1]);
       const p=prior[i]/hist.pair[prefix];
       const q=oddsShape?odds[i]/oddsShape.pair[prefix]:n;
       return blend(blend(n,p,correction),q,market);
     });
     norm(tc).forEach((x,i)=>third[prefix+remaining[i]]=x);
   }
 }
 return triples.map(t=>fp[+t[0]-1]*second[t.slice(0,2)]*third[t]);
}
function card(p){
 if(p.length!==120||p.some(x=>!Number.isFinite(x)||x<0)||Math.abs(p.reduce((s,x)=>s+x,0)-1)>1e-8)throw Error('bad probability mass');
 const z=triples.map((c,i)=>[c.split('').join('-'),p[i],i]).sort((a,b)=>b[1]-a[1]||a[2]-b[2]).slice(0,13).map(x=>x[0]);
 return {combos:z,honmei:z.slice(0,3),osae:z.slice(3,8),ana:z.slice(8,13)};
}
function measure(rows,get){
 let hit=0,paid=0,logLoss=0;
 const memo=new Map();
 for(const r of rows){
   // Historical-only: the input tuple is exactly venue and B context.
   const k=r.jcd+'/'+r.context;
   if(!memo.has(k)){
     const p=get(r);memo.set(k,{p,top:new Set(card(p).combos)});
   }
   const {p,top}=memo.get(k),i=id.get(r.result.replaceAll('-','')),b=top.has(r.result);
   hit+=b;paid+=b?r.tri_pay:0;logLoss-=Math.log(Math.max(1e-12,p[i]));
 }
 return {n:rows.length,hit,roi:100*paid/(1300*rows.length),logLoss:logLoss/rows.length};
}
const step=(model,r,correction)=>conditional(model,r,{correction});
function history(rows,latest){
 const train25=train(rows,'2025-01-01');
 const filters=x=>rows.filter(r=>r.day.startsWith(x));
 const tested=[0,.25,.5,.75,1].map(correction=>({correction,...measure(filters('2025'),r=>conditional(train25,r,{correction}))}));
 const winner=[...tested].sort((a,b)=>b.hit-a.hit||a.logLoss-b.logLoss)[0].correction;
 const past=train(rows,'2026-01-01');
 const old=r=>step(past,r,0);
 const venueOnly=r=>step(past,{...r,context:undefined},winner);
 const held=filters('2026');
 return {training:past.n,coverage:Object.fromEntries([2022,2023,2024,2025,2026].map(x=>[x,filters(String(x)).length])),latest,
         winner,tuned:tested,out:{position:measure(held,old),conditional_venue:measure(held,venueOnly),conditional:measure(held,r=>conditional(past,r,{correction:winner}))}};
}
module.exports={boats,triples,id,train,conditional,card,measure,history,shape,marginals};
