'use strict';
const {evaluate}=require('./longshot-high-odds.cjs');
const average=xs=>xs.reduce((a,b)=>a+b,0)/xs.length;
const sigmoid=x=>1/(1+Math.exp(-Math.max(-30,Math.min(30,x))));
const columns=['marketMass','modelMass','marketFav','modelFav','wind','bestWinnerFirst'];
const dayOf=r=>r.key.slice(0,10);
function fit(train){
  const mu=columns.map(c=>average(train.map(r=>r.signal[c])));
  const sd=columns.map((c,j)=>Math.max(1e-6,Math.sqrt(average(train.map(r=>(r.signal[c]-mu[j])**2)))));
  const x=r=>[1,...columns.map((c,j)=>(r.signal[c]-mu[j])/sd[j])];
  const w=Array(columns.length+1).fill(0);
  const rows=train.map(r=>[x(r),Number(r.actualInBand)]);
  for(let i=0;i<400;i++){
    const grad=Array(w.length).fill(0);
    for(const [v,y] of rows){
      const err=sigmoid(v.reduce((u,t,j)=>u+t*w[j],0))-y;
      for(let j=0;j<w.length;j++)grad[j]+=err*v[j];
    }
    for(let j=0;j<w.length;j++)w[j]-=.12*(grad[j]/rows.length+(j ? .08*w[j] : 0));
  }
  return {w,mu,sd,predict:r=>sigmoid(x(r).reduce((u,v,j)=>u+v*w[j],0))};
}
function summarize(rows,picker){
  let hit=0,high=0,mass=0,paid=0,largest=0,largestUnits=0,slots=0;const wins=[];
  for(const r of rows){
    if(r.actualInBand)mass++;
    const pick=r.picks[picker], units=pick.top5.length;
    slots+=units;
    if(pick.rank<1||pick.rank>units)continue;
    hit++;if(r.actualHigh)high++;
    paid+=r.actualPay;
    if(r.actualPay>largest){largest=r.actualPay;largestUnits=units}
    wins.push({key:r.key,odds:pick.top5[pick.rank-1].odds,pay:r.actualPay});
  }
  const n=rows.length,smaller=slots-largestUnits;
  return {n,slots,inBand:mass,hit,high,paid,virtualReturn:slots?paid/slots:null,withoutBiggest:smaller?(paid-largest)/smaller:null,wins};
}
function compareMain(rows){
  const results={n:rows.length,kept8:0,old13:0,oldHole:0,newHole:{},new13:{},withAll5:rows.filter(r=>r.eligibleCount>=5).length};
  for(const r of rows){
    const kept=r.baseRank>=1&&r.baseRank<=8;
    if(kept)results.kept8++;
    if(kept||r.originalHole)results.old13++;
    if(r.originalHole)results.oldHole++;
    for(const p of Object.keys(r.picks)){
      const rank=r.picks[p].rank, added=rank>=1&&rank<=r.picks[p].top5.length;
      results.newHole[p]=(results.newHole[p]??0)+Number(added);
      results.new13[p]=(results.new13[p]??0)+Number(kept||added);
    }
  }
  return results;
}
function auc(rows,score){
  const y=rows.filter(r=>r.actualInBand).map(score),n=rows.filter(r=>!r.actualInBand).map(score);
  return y.length*n.length?average(y.flatMap(a=>n.map(b=>a>b?1:a===b?.5:0))):null;
}
function validate(rows,testDay,q=.25){
  const train=rows.filter(r=>dayOf(r)<testDay),test=rows.filter(r=>dayOf(r)===testDay);
  if(!(q>0&&q<1)||train.length<10||!test.length)throw Error('Need prior rows, a held-out day, and a valid selection fraction.');
  const model=fit(train);
  const scores={marketMass:r=>r.signal.marketMass,learned:model.predict,pickConfidence:r=>r.signal.bestWinnerFirst};
  const output={testDay,q,train:train.length,test:test.length,trainInBand:train.filter(r=>r.actualInBand).length,
    wholeDay:{market:summarize(test,'market'),winnerFirst:summarize(test,'winnerFirst')},gates:{}};
  for(const [k,score] of Object.entries(scores)){
    const sorted=train.map(score).sort((a,b)=>b-a);
    const cutoff=sorted[Math.max(0,Math.ceil(q*train.length)-1)];
    const picked=test.filter(r=>score(r)>=cutoff);
    output.gates[k]={cutoff,auc:auc(test,score),market:summarize(picked,'market'),winnerFirst:summarize(picked,'winnerFirst'),gateKeys:picked.map(r=>r.key)};
  }
  return output;
}
module.exports={validate,fit,summarize,compareMain};
if(typeof process!=='undefined'&&require.main===module){
  const fs=require('node:fs');
  const sep=process.argv.indexOf('--',4);
  if(sep<5||sep===process.argv.length-1){console.error('Usage: node longshot-race-gate.cjs TEST_YYYY-MM-DD LIVE_RECORD.json LOG... -- ODDS...');process.exit(2);}
  const jsonl=f=>fs.readFileSync(f,'utf8').split(/\r?\n/).filter(x=>x.trim()).map(JSON.parse);
  const rec=JSON.parse(fs.readFileSync(process.argv[3],'utf8')).races;
  const logs=process.argv.slice(4,sep).flatMap(jsonl),odds=process.argv.slice(sep+1).flatMap(jsonl);
  const skip=evaluate(rec,logs,odds,5,70,'skip',300).detail;
  const bets=evaluate(rec,logs,odds,5,70,'bet',300,8).detail;
  console.log(JSON.stringify({skip:validate(skip,process.argv[2]),recommended:compareMain(bets)},null,2));
}
