"""通过 Flask 测试客户端走完整 HTTP 流程。"""
from __future__ import annotations
import io, math, random, sys, tempfile
from pathlib import Path
from PIL import Image, ImageDraw
sys.path.insert(0, "/workspace"); sys.path.insert(0, "/opt/pointwise-env/site-packages")

from drumtrace.web import create_app

W, H = 900, 300

def plate(path, seed, t0, duration, fold=None):
    rng = random.Random(seed)
    img = Image.new("RGB", (W, H), (245, 232, 199)); d = ImageDraw.Draw(img)
    left, right, base = 40, W-40, 170
    pps = (right-left)/duration
    pts=[]
    for x in range(left,right):
        st=t0+(x-left)/pps
        mm = 0.25*math.sin(st*0.5) + (1.7 if st>=36 else 0.0)
        pts.append((x, base-mm*14+rng.uniform(-.3,.3)))
    if fold:
        f0,f1=fold
        d.line(pts[:f0],fill=(40,44,40),width=3); d.line(pts[f1:],fill=(40,44,40),width=3)
        d.rectangle((left+f0,60,left+f1,260),fill=(226,205,172))
    else:
        d.line(pts,fill=(40,44,40),width=3)
    img.save(path,"PNG",dpi=(240,240))
    return left,right,base

def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp); pa,pb=tmp/"a.png",tmp/"b.png"
        la,ra,base=plate(pa,1,0.0,50.0); lb,rb,_=plate(pb,2,30.0,40.0,fold=(95,108))
        app=create_app(tmp/"data"); c=app.test_client()
        col_resp=c.post("/api/collections",json={"accession":"H-1","name":"HTTP","description":"","station":"ST"})
        col=col_resp.get_json(); col_id=[col["id"]]
        def upload(path,title):
            with open(path,"rb") as f:
                data={"file":(io.BytesIO(f.read()),path.name),"title":title,"page":"1","origin":"synthetic",
                      "event_date":"1964-10-21","note":"","collection":col_id[0]}
                return c.post("/api/scans",data=data,content_type="multipart/form-data").get_json()
        r1=upload(pa,"前段"); r2=upload(pb,"后段")
        if "id" not in r1: print("UPLOAD A FAIL", r1)
        if "id" not in r2: print("UPLOAD B FAIL", r2)
        sa,sb=r1,r2
        def scale(sid,left,right,t0,dur):
            return c.put(f"/api/scans/{sid}/settings/scale",json={"data":{
                "zero":{"x":left,"y":base},"timing":{"x":right,"y":base},
                "amplitude":{"x":left,"y":base-40},"seconds_extent":dur,"mm_extent":2.0,"start":t0,"marks":[]}})
        assert scale(sa["id"],la,ra,"1964-10-21T00:00:00Z",50.0).status_code==200
        assert scale(sb["id"],lb,rb,"1964-10-21T00:00:30Z",40.0).status_code==200
        lane=lambda l,r:{"name":"主笔道","region":{"left":l,"top":base-60,"right":r,"bottom":base+60},
                         "anchors":[],"maximum_step":8,"weight":.04,"confidence_floor":.27}
        ta=c.post(f"/api/scans/{sa['id']}/tools/trace",json=lane(la,ra)).get_json()
        tb=c.post(f"/api/scans/{sb['id']}/tools/trace",json=lane(lb,rb)).get_json()
        plan={"second":sb["id"],"window":{"start":32.0,"stop":45.0},"tolerance_mm":1.5,"keep_seconds":.5,
              "preference":"steady","width":900,"height":240,"first_trace":ta["id"],"second_trace":tb["id"]}
        sp=c.post(f"/api/scans/{sa['id']}/tools/splice",json=plan)
        assert sp.status_code==201, sp.get_json()
        splice_id=sp.get_json()["id"]; payload=sp.get_json()["payload"]
        print("HTTP splice created:", splice_id[:8], "junction", payload["junction"]["station_seconds"])
        # 接点回看 probe
        probe=c.post(f"/api/results/{splice_id}/splice-probe",
                     json={"station_seconds":payload["junction"]["station_seconds"]})
        assert probe.status_code==200
        pr=probe.get_json(); assert pr["sources"]["a"]["eligible"] and pr["sources"]["b"]["eligible"]
        print("probe a/b:", pr["sources"]["a"]["status"], pr["sources"]["b"]["status"])
        # 预览图可下载
        asset=c.get(f"/api/results/{splice_id}/asset/preview")
        assert asset.status_code==200 and asset.data[:4]==b"\x89PNG", asset.status_code
        # CSV
        csv_resp=c.get(f"/api/results/{splice_id}/asset/csv")
        assert csv_resp.status_code==200 and b"station_seconds" in csv_resp.data
        print("csv head:", csv_resp.data.splitlines()[0].decode())
        # 拼接到时读签（强制接点在阶跃之后）
        target=next(x["station_seconds"] for x in payload["candidates"] if 36.4<x["station_seconds"]<38.0)
        sp2=c.post(f"/api/scans/{sa['id']}/tools/splice",json={**plan,"junction_seconds":target}).get_json()
        reading={"label":"P","phase":"P","quiet":{"start":2.0,"stop":10.0},"search":{"start":33.0,"stop":44.0},
                 "threshold":.6,"hold":1.5,"polarity":"up","splice":sp2["id"]}
        arr=c.post(f"/api/scans/{sa['id']}/tools/splice-arrival",json=reading)
        assert arr.status_code==201, arr.get_json()
        ap=arr.get_json()["payload"]
        print("splice-arrival:", ap["status"], ap["can_enter"], ap["reading"]["verification"]["status"])
        assert ap["can_enter"] and ap["reading"]["verification"]["status"]=="entered_single_scan"
        # 复核确认
        rev=c.post(f"/api/results/{arr.get_json()['id']}/reviews",
                   json={"decision":"confirmed","reviewer":"测试员","reason":""})
        assert rev.status_code==201, rev.get_json()
        # 普通单扫读签不受影响
        single=c.post(f"/api/scans/{sa['id']}/tools/arrival",
                      json={"label":"P","phase":"P","quiet":{"start":2,"stop":10},"search":{"start":10,"stop":25},
                            "threshold":.15,"hold":.3,"polarity":"either","trace":ta["id"]})
        assert single.status_code==201 and single.get_json()["payload"]["status"]=="entered"
        print("single arrival still works")
        # overview 暴露新工具
        ov=c.get("/api/overview").get_json()
        assert "splice" in ov["tools"] and "splice-arrival" in ov["tools"]
        print("HTTP FLOW OK")

if __name__=="__main__":
    main()
