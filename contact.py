"""Render only the selected moments. Search itself never opens the footage."""
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps
import av, json


def render(folder, answers, out):
    items = json.loads(answers.read_text(encoding="utf8"))
    page = Image.new("RGB", (1280, 408*((len(items)+1)//2)), "#101925")
    pen = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=21)
    for i, a in enumerate(items):
        x, y = 640*(i%2), 408*(i//2)
        if a["status"] == "NOT_FOUND":
            pen.text((x+14,y+13),a["id"]+"    /    NOT_FOUND",font=font,fill="#B3ECE2")
            pen.text((x+175,y+200),"No supporting frame",font=font,fill="#CCD6E2")
            continue
        with av.open(str(folder / (a["video_id"] + ".mp4"))) as c:
            stream = c.streams.video[0]
            origin = next(c.decode(stream)).pts
            target = origin + round(a["time_s"]/float(stream.time_base))
            c.seek(target, stream=stream)
            frame = next(f for f in c.decode(stream) if f.pts >= target)
            assert abs(frame.pts-target)<=1
            page.paste(ImageOps.contain(frame.to_image(), (624,351)),(x+8,y+49))
        pen.text((x+14,y+13),f'{a["id"]}    /    {a["video_id"]}    /    {a["time_s"]:g} s',font=font,fill="#B3ECE2")
    page.save(out, quality=95)


if __name__ == "__main__":
    render(*map(Path,sys.argv[1:]))
