"""Run a replication group using a separate read-only data directory."""
from pathlib import Path
import os,sys,subprocess,csv,hashlib
from html import escape
root=Path(__file__).resolve().parent
out=root/'output/2026'
groups={'estimates':['estimate','mode2018'],'checks':['checks','field','observed','pca','measurement','thresholds'],'selection':['h3_selection'],'prediction':['forecast','raw_counts','compare_purchase_models'],'survey':['vt1_gap','vt1_companions','vt2_latent','validation','supplement','intention_ols','validation1_rule_support'],'history':['history_auc'],'field_checks':['field_checks'],'survey_refits':['survey_refits'],'refits':['refits'],'recent_play':['recent_play'],'two_part_controls':['two_part_controls'],'two_part_2018':['two_part_2018'],'support_weights':['support_weights'],'diagnostics':['diagnostics'],'verify':['verify']}
def locate():
    cfg=root/'.data_path'
    value=os.getenv('GAMING_DATA') or (cfg.read_text(encoding='utf-8-sig').strip() if cfg.exists() else str(root/'data'))
    p=Path(value).expanduser().resolve()
    return p/'data' if (p/'data').is_dir() else p
def rows(name):
    with (root/'maps'/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def index(local=False):
    parts=['''<!doctype html><meta charset="utf-8"><title>Replication guide</title><style>body{font:16px/1.55 system-ui;color:#183447;margin:4vw}td,th{padding:12px;vertical-align:top;text-align:left;border-bottom:1px solid #ccd5da}th{background:#183447;color:white}a{color:#085f6c;overflow-wrap:anywhere}td:first-child{width:21%;font-weight:600}details{max-width:25vw}</style><h1>Agency and communion in online games</h1><p>See <a href="README.md">setup</a> and <a href="docs/METHODS.md">methods</a>. Run <code>python reproduce.py verify</code> to check the data, or <code>python reproduce.py all</code> to refit all groups.</p><table><tr><th>Analysis and command</th><th>Data</th><th>Programs</th><th>Evidence</th></tr>''']
    for row in rows('TABLE_TO_TASK.csv'):
        names=row['Inputs'].split()
        src=[root/q for q in row['Code'].split()]
        files=[]
        for q in row['Evidence'].split():
            found=sorted(out.glob(q))
            if not found:raise FileNotFoundError(q)
            files.extend(found)
        def links(paths):
            if not all(p.is_file() for p in paths):raise FileNotFoundError(str(paths))
            txt='<br>'.join('<a href="'+escape(p.relative_to(root).as_posix() if p.is_relative_to(root) else p.as_uri())+'">'+escape(p.name)+'</a>' for p in paths)
            return f'<details><summary>{len(paths)} files</summary>{txt}</details>' if len(paths)>6 else txt
        inputs=links([locate()/q for q in names]) if local else '<br>'.join(names)
        parts.append('<tr><td>'+escape(row['Analysis'])+'<br><code>python reproduce.py '+row['Run']+'</code></td><td>'+inputs+'</td><td>'+links(src)+'</td><td>'+links(files)+'</td></tr>')
    p=root/('.dashboard.local.html' if local else 'dashboard.html')
    p.write_text(''.join(parts)+'</table>',encoding='utf8')
    return p
def main(key):
    if not __debug__:raise SystemExit('Enable Python assertions.')
    for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS'):os.environ[k]='1'
    os.environ.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(root),GAMING_DATA=str(locate()))
    if key=='index':return index()
    if key not in [*groups,'all']:raise SystemExit('Choose all or '+', '.join(groups))
    for item in rows('DATA_SHA256.csv'):
        f=locate()/item['name']
        if not f.is_file():raise SystemExit(f'Missing {f}. Run python reproduce.py setup "<shared folder>/transparency_202612"')
        if hashlib.sha256(f.read_bytes()).hexdigest()!=item['sha256']:raise SystemExit(f'Input version mismatch: {f.name}')
    out.mkdir(exist_ok=True,parents=True)
    for k in (groups if key=='all' else [key]):
        for name in groups[k]:
            print('Running',name,flush=True)
            subprocess.run([sys.executable,str(root/'tasks'/(name+'.py'))],cwd=root,check=True)
    if key in ('verify','all'):index()
if __name__=='__main__':
    if sys.argv[1:2]==['setup']:
        p=Path(sys.argv[2]).expanduser().resolve()
        if not (p/'data/panel.csv').exists() and not (p/'panel.csv').exists():raise SystemExit('Expected transparency_202612 or its data directory.')
        (root/'.data_path').write_text(str(p),encoding='utf8')
        print('Saved local data directory.')
    else:main(sys.argv[1] if len(sys.argv)>1 else 'verify')
