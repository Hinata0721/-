'use strict';
const sum=a=>a.reduce((x,y)=>x+y,0);
const band=r=>r.tri_pay>=7000&&r.tri_pay<=30000;
const wild=r=>r.tri_pay>30000;
const weather=w=>!Number.isFinite(w)||w<0?null:w<=2?0:w<=4?1:2;
const g=x=>x===1?0:x<=3?1:2;
const pattern=c=>{
  const [a,b,d]=c.split('-').map(Number);
  return 4*g(a)+2*Number(b===1)+Number(d>=4);
};
function cell(){return {n:0,y:0,z:0,p:Array(12).fill(0)};}
function add(q,r){q.n++;if(band(r)){q.y++;q.p[pattern(r.result)]++;}if(wild(r))q.z++;}
const shrink=(q,p,k)=>(q.y+k*p)/(q.n+k);
const lim=(x,lo,hi)=>Math.min(hi,Math.max(lo,x));
const probPat=(q,prior,k)=>q.p.map((v,i)=>(v+k*prior[i])/(q.y+k));
function fit(rows,asOf){
  const t=cell(),vk=Array.from({length:25},cell),wk=Array.from({length:3},cell);
  const vw=Array.from({length:25},()=>Array.from({length:3},cell));
  for(const r of rows){
    if(!(r.day<asOf))continue;
    if(r.jcd<1||r.jcd>24||!Number.isFinite(r.tri_pay)||r.tri_pay<=0||!/^[1-6]-[1-6]-[1-6]$/.test(r.result)||new Set(r.result.split('-')).size!==3)continue;
    add(t,r);add(vk[r.jcd],r);
    const w=weather(r.wind);
    if(w!==null){add(wk[w],r);add(vw[r.jcd][w],r);}
  }
  if(!t.n)throw Error('no training outcomes before cutoff');
  const global=shrink(t,.2,20);
  const globalPat=t.p.map(x=>(x+1)/(t.y+12));
  const wind=wk.map(c=>shrink(c,global,120));
  const venue=vk.map((q,j)=>{
    const rate=shrink(q,global,120), basePat=probPat(q,globalPat,120);
    const byWind=vw[j].map((x,k)=>{
      const prior=lim(rate+wind[k]-global,.015,.85);
      const wPat=probPat(x,basePat,160);
      return {n:x.n,rate:shrink(x,prior,160),tilt:wPat.map((v,i)=>lim(v/globalPat[i],.65,1.55))};
    });
    return {n:q.n,y:q.y,z:q.z,rate,tilt:basePat.map((v,i)=>lim(v/globalPat[i],.65,1.55)),byWind};
  });
  return {asOf,n:t.n,labelCount:t.y,global,wind,venue};
}
function risk(model,jcd,wind,mode){
  if(mode==='global')return model.global;
  const v=model.venue[jcd];
  if(!v)return model.global;
  const w=weather(wind);
  if(mode==='venue'||w===null)return v.rate;
  return v.byWind[w].rate;
}
function compareHistory(rows,from,to,model){
  const test=rows.filter(r=>r.day>=from&&r.day<to), positives=test.filter(band).length, stats={};
  for(const mode of ['global','venue','venueWind']){
    const pairs=test.map(r=>{const p=risk(model,r.jcd,r.wind,mode);return [p,+band(r)]}).sort((a,b)=>a[0]-b[0]);
    let rank=0,bs=0,ll=0;
    for(let i=0;i<pairs.length;){
      let j=i+1;while(j<pairs.length&&pairs[j][0]===pairs[i][0])j++;
      for(let k=i;k<j;k++){
        const [p,y]=pairs[k];
        if(y)rank+=(1+i+j)/2;
        bs+=(p-y)**2;ll-=y?Math.log(p):Math.log(1-p);
      }
      i=j;
    }
    stats[mode]={brier:bs/test.length,logLoss:ll/test.length,
      auc:positives&&test.length>positives?(rank-positives*(positives+1)/2)/(positives*(test.length-positives)):null};
  }
  const venueCounts=Array.from({length:25},cell);
  for(const r of test)add(venueCounts[r.jcd],r);
  return {from,to,trainN:model.n,n:test.length,positives,stats,venues:venueCounts.map((v,j)=>({j,n:v.n,y:v.y,z:v.z,forecast:model.venue[j].rate}))};
}
function backtests(rows){
  return [['2025-01-01','2026-01-01'],['2026-01-01','2026-07-01'],['2026-07-01','2026-12-04']].map(([a,b])=>compareHistory(rows,a,b,fit(rows,a)));
}
module.exports={band,pattern,weather,fit,risk,compareHistory,backtests};
if(typeof process!=='undefined'&&require.main===module){
  const fs=require('node:fs');
  const input=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
  const mode=process.argv[3];
  if(mode==='--params'){
    const m=fit(input.races,'2026-12-04');
    function trim(v){return Array.isArray(v)?v.map(trim):v!==null&&typeof v==='object'?Object.fromEntries(Object.entries(v).map(([k,x])=>[k,trim(x)])):typeof v==='number'&&!Number.isInteger(v)?Number(v.toFixed(5)):v;}
    console.log(JSON.stringify(trim(m)));
  }else {
    const m=fit(input.races,'2026-12-04');
    console.log(JSON.stringify({calendar:Object.keys(input.coverage).length,rows:input.races.length,
      train:m.n,global:m.global,wind:m.wind,venues:m.venue.map((v,j)=>({j,n:v.n,y:v.y,z:v.z,p:v.rate})),
      history:backtests(input.races)},null,2));
  }
}
