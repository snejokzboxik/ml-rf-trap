"""Render delivered PDFs, check vector content and assemble visual QA contact sheets."""
from common import *
import pymupdf
from PIL import Image,ImageDraw

def main():
    folder=BASE/'environment/pdf_render_checks'; folder.mkdir(exist_ok=True)
    rows=[]; paths=[]
    manifest=json.loads((BASE/'figures/figure_manifest.json').read_text())
    for item in manifest:
        path=BASE/item['pdf']; doc=pymupdf.open(path); assert len(doc)==1
        page=doc[0]; images=page.get_images()
        assert not images, f'Unexpected raster image in vector figure {path}'
        assert len(page.get_text())>30
        assert (BASE/item['data']).is_file() and (BASE/item['preview']).is_file()
        rendered=folder/(path.stem+'.png'); page.get_pixmap(matrix=pymupdf.Matrix(1.8,1.8)).save(str(rendered)); paths.append(rendered)
        rows.append(dict(file=item['pdf'],pages=len(doc),raster_images=len(images),text_characters=len(page.get_text()),data_rows=len(pd.read_csv(BASE/item['data']))))
    width=2400; tileh=440; nr=(len(paths)+2)//3
    sheet=Image.new('RGB',(width,nr*tileh),'white'); draw=ImageDraw.Draw(sheet)
    for i,path in enumerate(paths):
        im=Image.open(path).convert('RGB'); im.thumbnail((780,400)); x=(i%3)*800; y=(i//3)*tileh
        sheet.paste(im,(x+(800-im.width)//2,y+25)); draw.text((x+10,y+4),path.stem,fill='black')
    sheet.save(BASE/'environment/figure_contact_sheet.png')
    json_out(BASE/'environment/pdf_checks.json',rows)
    log(f'{len(rows)} single-page vector PDFs rendered and data links verified; manual visual inspection required separately')

if __name__=='__main__': main()
