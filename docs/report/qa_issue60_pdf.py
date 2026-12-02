"""Issue #60 PDF preflight: page count, sections, text boundaries, and renderability.
Does not replace manual inspection or verify financial source numbers.

Usage: python qa_pdf.py path/to/report.pdf --output qa_directory
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import fitz
from PIL import Image, ImageDraw

HEADINGS={
    '01 개요·아키텍처': '프로젝트 목표와 시스템 범위',
    '02 데이터·전처리': '자산 유니버스와 데이터 계약',
    '03 RL 환경': 'PPO 상태·행동·보상',
    '04 보상함수': '세 보상 함수의 설계',
    '05 백테스트': '기존 W2 전략별 성능지표',
    '06 SHAP': '정책 출력의 SHAP 설명',
    '07 ANOVA': '기존 W2 통계 검정',
    '08 한계·개선': '실험의 주요 한계',
}

def run(pdf_path:Path,out:Path):
    out.mkdir(parents=True,exist_ok=True)
    doc=fitz.open(pdf_path)
    count=len(doc)
    full='\n'.join(page.get_text('text') for page in doc)
    checks={name:(title in full) for name,title in HEADINGS.items()}
    qa=[]; clipped=[]; blank=[]
    for index,page in enumerate(doc):
        text=page.get_text('text')
        if len(text.strip())<100:blank.append(index+1)
        issue=[]
        for blk in page.get_text('blocks'):
            if blk[6]!=0:continue
            x0,y0,x1,y1=blk[:4]
            if x0 < 9 or y0 < 8 or x1 > page.rect.width-9 or y1 > page.rect.height-8:
                issue.append([round(x0,2),round(y0,2),round(x1,2),round(y1,2)])
        if issue:clipped.append({'page':index+1,'blocks':issue})
        pix=page.get_pixmap(matrix=fitz.Matrix(1.05,1.05),alpha=False)
        image=Image.frombytes('RGB',[pix.width,pix.height],pix.samples)
        image.save(out/f'page-{index+1:02d}.png')
        thumb=image.copy();thumb.thumbnail((230,340));qa.append(thumb)
    cols=4;gap=14;boxw=254;boxh=370
    montage=Image.new('RGB',(cols*boxw,((count+cols-1)//cols)*boxh),'#E6EDF0')
    d=ImageDraw.Draw(montage)
    for i,img in enumerate(qa):
        x=i%cols*boxw+14;y=i//cols*boxh+22
        montage.paste(img,(x,y));d.text((x,y-16),f'Page {i+1}',fill='#234757')
    montage.save(out/'page_overview.png')
    result={
        'pdf':str(pdf_path), 'pages':count, 'passed_page_count':count>=20,
        'required_sections':checks, 'passed_required_sections':all(checks.values()),
        'financial_disclaimer_present':('금융 면책' in full and '투자 자문' in full),
        'blank_pages':blank,'out_of_bounds_text_blocks':clipped,
        'replacement_char_found':'\ufffd' in full,
        'rendered_pages':count,
        'manual_review_outstanding':[
            '전 페이지 100% 확대 상태에서 표·이미지·인용·수치 대조',
            '원본 GitHub figure PNG와 PDF 내 재구성 차트의 차이 검토',
            '최종 합의된 8개 섹션·공식 평가 프로토콜의 제출 전 검토',
        ]
    }
    (out/'qa.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('pdf',type=Path);ap.add_argument('--output',type=Path,default=Path('pdf-qa-out'));a=ap.parse_args()
    result=run(a.pdf,a.output)
    print(json.dumps({key:result[key] for key in ('pages','passed_page_count','passed_required_sections','blank_pages','out_of_bounds_text_blocks','replacement_char_found')},ensure_ascii=False,indent=2))
    if not(result['passed_page_count'] and result['passed_required_sections'] and result['financial_disclaimer_present'] and not result['blank_pages'] and not result['out_of_bounds_text_blocks'] and not result['replacement_char_found']):
        raise SystemExit(1)
