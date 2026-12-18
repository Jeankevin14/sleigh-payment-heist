import sys, json
from playwright.sync_api import sync_playwright
SITE=sys.argv[1]; fails=[]
def ck(name,cond,info=""):
    print(("PASS " if cond else "FAIL ")+name+(" "+str(info) if not cond else "")); 
    if not cond: fails.append(name)
mock="""window.supabase={createClient(){const T={profiles:[{id:'1',email:'a@b.com',role:'Admin'}],cases:[],alerts:[]};window.T=T;const u={id:'1',email:'a@b.com'};
return{auth:{signUp:async()=>({data:{user:u,session:{}}}),signInWithPassword:async()=>({data:{user:u,session:{}}}),signOut:async()=>({}),getSession:async()=>({data:{session:null}}),onAuthStateChange(){},resetPasswordForEmail:async()=>({data:{}})},
from:n=>({select:async()=>({data:T[n]}),upsert:async r=>{T[n].push(r);return{}}})}}}"""
with sync_playwright() as p:
    b=p.chromium.launch(); g=b.new_page(viewport={"width":1280,"height":900}); err=[]; g.on("pageerror",lambda e:err.append(str(e)))
    g.route("**/supabase.js",lambda r:r.fulfill(body=mock,content_type="text/javascript"))
    g.route("http://t.local/",lambda r:r.fulfill(path=SITE)); g.goto("http://t.local/")
    ck("hero says test-period", "test-period payments" in g.inner_text("body").lower())
    g.fill("#em","a@b.com"); g.fill("#pw","secret1"); g.click("#go"); g.wait_for_selector("nav")
    tab=lambda t:(g.click(f"button[data-t='{t}']"),g.wait_for_timeout(150))
    txt=lambda:g.inner_text("#page")
    # existing flow
    tab("Check payment"); g.select_option("#s","1"); g.click("#run"); g.wait_for_selector("#res .High, #res .Low, #res .Medium"); tab("Investigate"); g.fill("#nt","hi"); g.click("#save"); g.wait_for_selector("text=Saved")
    ck("case saved to (mock) db", g.evaluate("T.cases.length")==1)
    # currency EUR
    if "€" not in g.inner_text("#cur"): g.click("#cur")
    g.evaluate("document.querySelector('#cur')&&0")
    cur=g.evaluate("localStorage.getItem('sph_cur')"); print("cur state",cur)
    def eur_mode():
        if g.evaluate("localStorage.getItem('sph_cur')")!="EUR": g.click("#cur")
    def inr_mode():
        if g.evaluate("localStorage.getItem('sph_cur')")!="INR": g.click("#cur")
    eur_mode(); tab("Dashboard"); t=txt()
    ck("dataset 284,807","284,807" in t); ck("492 frauds","492" in t); ck("prevalence 0.1727%","0.1727%" in t); ck("test period 56,962","56,962" in t)
    ck("full dataset tile not 56,962", "Full dataset\n284,807" in t.replace("\n\n","\n"), t[:600])
    ck("recall range 65%–85%","65%–85%" in t); ck("cost €564–€5,612","€564–€5,612" in t); ck("saved 36%–90%","36%–90%" in t); ck("bootstrap wording","not guaranteed future performance" in t)
    ck("ring relabelled","no review limit" in t.lower())
    tab("Alerts"); t=txt()
    ck("uncapped 56 of 75 75%","56 of 75" in t and "75%" in t); ck("capped 48 of 75 64%","48 of 75" in t and "64%" in t); ck("capped cost €2,690.08","€2,690.08" in t); ck("uncapped cost €2,713.17","€2,713.17" in t)
    ck("not same metric text","not compare them as if they were the same metric" in t.replace("\n"," ") or "different questions" in t)
    ck("queue still present","Today's review queue" in t.upper().title() or "review queue" in t.lower())
    tab("Reports"); t=txt(); print("ERR so far:",err)
    ck("cost chart svg", g.locator("#costchart svg").count()==1); ck("selected 0.7137 shown","0.7137" in t); ck("validation cost €4,490","€4,489.86" in t, t[t.find('Validation cost'):][:80])
    ck("why text","validation data only" in t); ck("test not used","never used to choose" in t)
    g.evaluate("(()=>{const s=document.getElementById('sl');s.value='0.5';s.dispatchEvent(new Event('input',{bubbles:true}))})()"); t=txt(); ck("slider updates to 0.50 / €4,524.86","0.50" in t and "€4,524.86" in t)
    g.click("#bk"); ck("back to selected","selected" in g.inner_text("#costchart"))
    g.check("#tt"); ck("test toggle shows reference cost","Test cost (reference only)" in txt()); g.uncheck("#tt")
    g.locator("#hv").scroll_into_view_if_needed(); g.wait_for_timeout(300); box=g.locator("#hv").bounding_box(); print("BOX",box,g.evaluate(f"(()=>{{const e=document.elementFromPoint({box['x']+box['width']*0.3},{box['y']+30});return e&&(e.id||e.tagName)}})()")); g.mouse.move(box["x"]+box["width"]*0.3,box["y"]+200); g.mouse.move(box["x"]+box["width"]*0.3+1,box["y"]+201); ck("hover moves marker","0.30" in g.inner_text("#costchart"), g.inner_text("#costchart")[-300:])
    ck("PR chart op point","88.9%" in txt() and "74.7%" in txt() and "0.7137" in g.inner_text("#prchart"))
    ck("uncertainty on reports","65%–85%" in txt())
    inr_mode(); tab("Reports"); t=txt(); ck("INR: costs show ₹ and (€564)","₹" in t and "(€564)" in t and "(€5,612)" in t)
    ck("INR: chart axis ₹","₹" in g.inner_text("#costchart"))
    tab("Users"); tab("Dashboard")
    # CSV downloads still work
    tab("Reports")
    with g.expect_download() as d: g.click("#dl1")
    ck("CSV download works", d.value.suggested_filename=="fraud_report.csv")
    # mobile overflow
    g.set_viewport_size({"width":390,"height":800})
    for t in ["Dashboard","Check payment","Alerts","Investigate","Reports","Users"]:
        tab(t); w=g.evaluate("document.documentElement.scrollWidth"); ck(f"390px no horizontal scroll: {t}", w<=391, w)
    tab("Reports"); g.screenshot(path="/tmp/p0/shot_reports_m.png",full_page=True)
    g.set_viewport_size({"width":1280,"height":900})
    for t in ["Dashboard","Alerts","Reports"]: tab(t); g.screenshot(path=f"/tmp/p0/shot_{t}.png",full_page=True)
    ck("no page errors",not err,err); b.close()
print("FAILS:",fails); sys.exit(1 if fails else 0)
