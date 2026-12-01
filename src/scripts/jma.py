"""気象庁の天気予報（https://www.jma.go.jp/bosai/forecast/）: 会場のある都府県の今日の天気・風の予報文。ボートレース公式以外。"""
import json, subprocess
PREF = {1: "100000", 2: "110000", 3: "130000", 4: "130000", 5: "130000", 6: "220000", 7: "230000", 8: "230000", 9: "240000",
        10: "180000", 11: "250000", 12: "270000", 13: "280000", 14: "360000", 15: "370000", 16: "330000", 17: "340000",
        18: "350000", 19: "350000", 20: "400000", 21: "400000", 22: "400000", 23: "410000", 24: "420000"}
def forecast(jcd):
    code = PREF.get(int(jcd))
    r = subprocess.run(["curl", "-s", "-f", "-m", "40", f"https://www.jma.go.jp/bosai/forecast/data/forecast/{code}.json"], capture_output=True)
    if r.returncode != 0: return None
    try:
        d = json.loads(r.stdout)
        ts = d[0]["timeSeries"][0]; a = ts["areas"][0]
        return dict(area=a["area"]["name"], weather=a["weathers"][0].replace("　", " "), wind=a.get("winds", [""])[0].replace("　", " "),
                    reported=d[0]["reportDatetime"][11:16], office=d[0]["publishingOffice"])
    except Exception:
        return None
if __name__ == "__main__":
    print(forecast(20))
