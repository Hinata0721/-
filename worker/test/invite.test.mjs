import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { webcrypto, createHash } from "node:crypto";
import { DatabaseSync } from "node:sqlite";
import { test } from "node:test";
import vm from "node:vm";
import { loginPage, adminPage } from "../src/ui.js";

const source = (await readFile(new URL("../src/store.js", import.meta.url), "utf8"))
  .replace(/^import [\s\S]*? from "[^"]+";\n/gm, "")
  .replace("export class AuthStore", "class AuthStore");
const AuthStore = new Function("DurableObject", "randBytes", "b64u", "sha256hex", "json",
  "generateRegistrationOptions", "cleanName", `${source}\nreturn AuthStore;`)(
  class {}, n => webcrypto.getRandomValues(new Uint8Array(n)),
  b => Buffer.from(b).toString("base64url"), s => createHash("sha256").update(s).digest("hex"),
  (body, status=200, headers={}) => ({body,status,headers}),
  async () => ({challenge:"options"}), s => typeof s==="string"?s.trim().slice(0,20):"");

function setup(){
  const db = new DatabaseSync(":memory:");
  const sql = { exec(q,...args){
    if(q.includes("CREATE TABLE")){db.exec(q);return}
    const st=db.prepare(q);
    if(/^SELECT\b/i.test(q)){const a=st.all(...args);return {toArray:()=>a,one:()=>a[0]}}
    return {rowsWritten:Number(st.run(...args).changes)};
  }};
  const storage = {sql,transactionSync(fn){
    db.exec("BEGIN");
    try{const out=fn();db.exec("COMMIT");return out}catch(e){db.exec("ROLLBACK");throw e}
  }};
  const auth=new AuthStore({storage,blockConcurrencyWhile:fn=>fn()},{});
  auth.set("owner_done",true);
  auth.adminSession=async ctx=>ctx.owner?{}:null;
  auth.ownerOptions=async()=>({challenge:"owner"});
  auth.verifyAssertion=async ctx=>ctx.pass===false?{err:"no"}:{};
  auth.verifyRegistration=async ctx=>ctx.body.id?{id:ctx.body.id,publicKey:new Uint8Array([1])}:null;
  auth.applyCookie=async id=>id;
  auth.notifyOwnerOfRequest=async()=>{};
  let c=0;
  auth.newChal=function(kind,challenge,data,ttlMs=60000){
    const id=String(++c);
    sql.exec("INSERT INTO chal VALUES(?,?,?,?,?)",id,kind,challenge,JSON.stringify(data),Date.now()+ttlMs);
    return id;
  };
  const ctx={owner:true,origin:"https://site.test",rpID:"site.test",ip:"test",meta:{dev:"Test"}};
  async function issue(extra={}){
    const o=await auth.actOptions({...ctx,...extra,body:{action:"invite"}});
    if(o.status!==200)return o;
    return auth.act({...ctx,...extra,body:{action:"invite",cid:o.body.cid}});
  }
  const options = (invite) => auth.applyOptions({...ctx,body:{name:"guest",...(invite===undefined?{}:{invite})}});
  const submit = (o,id) => auth.apply({...ctx,body:{cid:o.body.cid,id}});
  const token = r => new URLSearchParams(new URL(r.body.inviteUrl).hash.slice(1)).get("invite");
  return {db,auth,issue,options,submit,token};
}
test("manager session and fresh owner verification required",async()=>{
  const t=setup();assert.equal((await t.issue({owner:false})).status,401);
  assert.equal((await t.issue({pass:false})).status,403);
  assert.equal(t.db.prepare("SELECT count(*) n FROM invites").get().n,0);
});
test("ordinary limit stays in force; a valid invitation admits exactly one pending application",async()=>{
  const t=setup();
  for(let i=0;i<20;i++)t.auth.hit("apall",20,1e6);
  assert.equal((await t.options()).status,429);
  assert.equal((await t.options("T".repeat(43))).status,410);
  const issued=await t.issue(), token=t.token(issued);
  assert.equal(issued.status,200);
  assert.equal(new URL(issued.body.inviteUrl).search,"");
  assert.notEqual(t.db.prepare("SELECT h FROM invites").get().h,token);
  assert.equal(t.db.prepare("SELECT count(*) n FROM logs WHERE text LIKE ?").get("%"+token+"%").n,0);
  const a=await t.options(token),b=await t.options(token);
  assert.equal(a.status,200);assert.equal(b.status,200);
  const results=await Promise.all([t.submit(a,"guest1"),t.submit(b,"guest2")]);
  assert.deepEqual(results.map(r=>r.status).sort(),[200,410]);
  assert.equal(t.db.prepare("SELECT status FROM reqs").get().status,"pending");
  assert.equal(t.db.prepare("SELECT role FROM creds").get().role,"u");
  assert.equal(t.db.prepare("SELECT pending FROM creds").get().pending,1);
  assert.equal((await t.options(token)).status,410);
});
test("failed verification does not consume the invitation",async()=>{
  const t=setup(), k=t.token(await t.issue());
  assert.equal((await t.submit(await t.options(k),undefined)).status,400);
  assert.equal((await t.submit(await t.options(k),"guest")).status,200);
});
test("expiry and emergency stop are checked after passkey verification",async()=>{
  const t=setup(), k=t.token(await t.issue()), o=await t.options(k);
  t.db.exec("UPDATE invites SET exp=0");assert.equal((await t.submit(o,"guest")).status,410);
  const k2=t.token(await t.issue()),o2=await t.options(k2);
  t.auth.verifyRegistration=async()=>{t.auth.set("lockdown",true);return {id:"guest"}};
  assert.equal((await t.submit(o2,"guest")).status,403);
  assert.equal(t.db.prepare("SELECT count(*) n FROM reqs").get().n,0);
});
test("a failed database insert rolls back consumption",async()=>{
  const t=setup(), k=t.token(await t.issue()),o=await t.options(k);
  t.db.exec("CREATE TRIGGER failreq BEFORE INSERT ON reqs BEGIN SELECT RAISE(ABORT, 'test'); END;");
  await assert.rejects(t.submit(o,"guest"),/test/);
  assert.equal((await t.options(k)).status,200);
  assert.equal(t.db.prepare("SELECT count(*) n FROM creds").get().n,0);
});
test("owner can issue at most five live links and epoch invalidates existing links",async()=>{
  const t=setup(), k=t.token(await t.issue());
  for(let i=0;i<4;i++)assert.equal((await t.issue()).status,200);
  assert.equal((await t.issue()).status,429);
  t.auth.set("epoch",2);
  assert.equal((await t.options(k)).status,410);
  assert.equal((await t.issue()).status,200);
});
test("generated scripts parse and public and admin entry points render",()=>{
  const login=loginPage("test",{ready:true,lockdown:false}),admin=adminPage("test","/_auth/a/example");
  for(const html of [login,admin]){
    const script=html.match(/<script nonce="test">([\s\S]*?)<\/script>/)[1];
    new vm.Script(script);
  }
  assert.match(login,/id="invite-note"/);
  assert.match(admin,/招待リンクを発行/);
});
