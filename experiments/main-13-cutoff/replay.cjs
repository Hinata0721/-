'use strict';
const C=Array.from({length:6},(_,i)=>i+1).flatMap(a=>[1,2,3,4,5,6].filter(b=>b!==a).flatMap(b=>[1,2,3,4,5,6].filter(c=>c!==a&&c!==b).map(c=>[a,b,c].join('-')))), valid=new Set(C);
const key=r=> Number(r.jcd)+'-'+Number(r.rno);
const arr=s=>s.trim().split('\n').filter(Boolean).map(JSON.parse);
const pset=(a,n)=>Array.isArray(a)&&a.length===n&&new Set(a).size===n&&a.every(x=>valid.has(x));
const names=['site','market','blend25','blend50','blend75','swap1','swap2','winner_mix'];
function day(d, l,o,y){
 const t=(s)=>/^\d\d:\d\d$/.test(s)?Date.parse(d+'T'+s+':00+09:00'):NaN;
 const map=new Map(),od=new Map();
 for(const v of arr(o)) if(v.day===d&&Number.isFinite(t(v.at))&&v.odds3t&&Object.keys(v.odds3t).length===120&&C.every(c=>Number(v.odds3t[c])>0&&Number.isFinite(Number(v.odds3t[c])))) {const k=key(v);if(!od.has(k))od.set(k,[]);od.get(k).push(v)}
 for(const r of arr(l)) {
 const k=key(r),at=Date.parse(r.at),cut=t(r.deadline)-300000;
 if(r.day!==d||r.version!=='2.1'||r.model!=='main'||!r.evidence?.complete||r.evidence.ex_n!==6||!pset(r.combos,13)||!pset(r.shadow?.combos18,18)||!r.shadow.probs18?.every(x=>Number.isFinite(x)&&x>0)||r.shadow.probs18.length!==18||!(cut-at>=0&&cut-at<=900000)||at<=(map.get(k)?.at??-1))continue;
 const book=(od.get(k)??[]).filter(v=>cut-t(v.at)>0&&cut-t(v.at)<=900000).sort((a,b)=>t(b.at)-t(a.at))[0];
 const a=y[k]; if(!book||!valid.has(a?.tri)||!Number.isFinite(a.tri_pay))continue;
 const site=r.combos, sorted=[...C].sort((a,b)=>Number(book.odds3t[a])-Number(book.odds3t[b])||C.indexOf(a)-C.indexOf(b)),market=sorted.slice(0,13);
 const p=Object.fromEntries(r.shadow.combos18.map((c,i)=>[c,r.shadow.probs18[i]]));
 const res={site,market};
 const blend=w=>[...r.shadow.combos18].sort((a,b)=> (1-w)*Math.log(p[b]/p[a])+w*Math.log(book.odds3t[a]/book.odds3t[b])||C.indexOf(a)-C.indexOf(b)).slice(0,13);
 for(const w of [25,50,75])res['blend'+w]=blend(w/100);
 for(const n of [1,2])res['swap'+n]=[...site.slice(0,13-n),...sorted.filter(x=>!site.includes(x)).slice(0,n)];
 const implied = c=>1/Number(book.odds3t[c]);
 const mp=C.reduce((u,c)=>{u[c[0]]=(u[c[0]]??0)+implied(c);return u},{});
 const modelFirst=r.win_probs;
 res.winner_mix=(Array.isArray(modelFirst)&&modelFirst.length===6&&modelFirst.every(x=>Number.isFinite(x)&&x>0)?[...C].sort((a,b)=>value(b)-value(a)||C.indexOf(a)-C.indexOf(b)):sorted).slice(0,13);
 function value(c){const w=modelFirst[Number(c[0])-1];return Math.sqrt(w*mp[c[0]])*implied(c)/mp[c[0]];}
 const pos=r.shadow.combos18.indexOf(a.tri);
 map.set(k,{day:d,k,at,grade:r.grade,pick:r.state==='bet',paid:a.tri_pay,first:site.some(x=>x[0]===a.tri[0]), first2:site.some(x=>x.slice(0,3)===a.tri.slice(0,3)), tail:pos>=0, win:Math.max(...r.win_probs??[0]),hits:Object.fromEntries(names.map(n=>[n,res[n].includes(a.tri)]))});
 }
 return [...map.values()];
}
function stats(rows) {
 if(!rows.length)return null;const m=Object.fromEntries(names.map(n=>{const win=rows.filter(r=>r.hits[n]), paid=win.reduce((q,r)=>q+r.paid,0);return [n,{hit:win.length,paid,roi:paid/(rows.length*13),roiTrim:null}]}));
 const big=rows.filter(r=>names.some(n=>r.hits[n])).sort((a,b)=>b.paid-a.paid)[0];
 if(big&&rows.length>1)for(const n of names)m[n].roiTrim=(m[n].paid-(big.hits[n]?big.paid:0))/((rows.length-1)*13);
 const miss=rows.filter(x=>!x.hits.site);
 return {n:rows.length,miss:{winner:miss.filter(r=>!r.first).length,second:miss.filter(r=>r.first&&!r.first2).length,third:miss.filter(r=>r.first2).length,modelTop18:miss.filter(r=>r.tail).length},m};
}
module.exports={day,stats,names};

if(require.main===module){
 const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto');
 const root=process.argv[2]; if(!root) throw Error('Usage: node replay.cjs SNAPSHOT_ROOT');
 const targets=require('./results.json').inputs,out={},combined=[];
 const summarize=r=>({all:stats(r),signal:stats(r.filter(x=>x.pick)),skip:stats(r.filter(x=>!x.pick))});
 for(const [d,p] of Object.entries(targets)){
  const s=p.map(({path:p,sha})=>{const buf=fs.readFileSync(path.join(root,p)); const id=crypto.createHash('sha1').update('blob '+buf.length+'\\0'.replace('\\0','\0')).update(buf).digest('hex'); if(id!==sha)throw Error('Blob mismatch '+p);return buf.toString('utf8');});
  const rows=day(d,s[0],s[1],JSON.parse(s[2]));out[d]=summarize(rows);combined.push(...rows);
 }
 out.development=summarize(combined.filter(x=>x.day<'2026-12-07'));
 out.validation=summarize(combined.filter(x=>x.day>='2026-12-07'));
 console.log(JSON.stringify(out,null,2));
}
