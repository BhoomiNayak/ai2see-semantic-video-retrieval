"""Pair each frozen top-1 frame with its new top-1 frame by query ID."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def paired(folder):
    answers = json.loads((folder/'answers.json').read_text())
    sheet = Image.open(folder/'contact_sheet.jpg')
    result = {}
    for i, answer in enumerate(answers):
        x = (i%2)*640 + 8
        y = (i//2)*408 + 49
        result[answer['id']] = (answer,sheet.crop((x,y,x+624,y+351)))
    return result


def compare():
    old, new = paired(Path('stage3_baseline')), paired(Path('.'))
    queries = json.loads(Path('queries.json').read_text())
    assert old.keys() == new.keys() == {q['id'] for q in queries}
    font = ImageFont.load_default(size=19)
    title = ImageFont.load_default(size=21)
    page = Image.new('RGB',(1280,440*len(queries)), '#101925')
    draw = ImageDraw.Draw(page)
    changes = []
    for i, q in enumerate(queries):
        key = q['id']
        y = i*440
        draw.text((10,y+6),key+'    '+q['text'],font=title,fill='white')
        for j,source in enumerate((old,new)):
            a,tile=source[key]
            page.paste(tile,(8+j*640,y+70))
            label='Stage 3' if not j else 'Stage 4'
            value = "NOT_FOUND" if a["status"]=="NOT_FOUND" else f"{a['video_id']}   {a['time_s']:g} s"
            draw.text((10+j*640,y+39),f"{label}    {value}",font=font,
                      fill='#ffc799' if not j else '#99edda')
        if any(old[key][0].get(field)!=new[key][0].get(field) for field in ('video_id','time_s')):
            changes.append(i)
    page.save('comparison.jpg',quality=93)
    if changes:
        summary = Image.new('RGB',(1280,440*len(changes)))
        for i,original in enumerate(changes):
            summary.paste(page.crop((0,440*original,1280,440*(original+1))),(0,i*440))
        summary.save('changed.jpg',quality=95)


if __name__ == '__main__':
    compare()
