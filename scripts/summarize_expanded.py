"""Report all evaluation recordings, counting each trial as a separate single-camera estimate."""
import json
from pathlib import Path
from single_arm_review import KEYS

def summarize():
    data=json.loads(Path('expanded-results.json').read_text())
    summary={'hashes':data.pop('hashes')}
    for group,rows in data.items():
        trials=[name for name in rows if name.count('-')==2]
        assert len(trials)==12
        s=summary[group]={'overall':rows['overall']}
        for m in ('previous','matched','expanded'):
            s[m]={'allPassed':sum(all(rows[n][m][k]['finalPass'] for k in KEYS) for n in trials)}
            for k in KEYS:
                a=rows['overall'][m][k]
                assert a['available']==sum(rows[n][m][k]['available'] for n in trials)
                s[m][k]={'passes':sum(rows[n][m][k]['finalPass'] for n in trials),
                          'lowerMAEThanMatched':sum(rows[n][m][k]['mae']<rows[n]['matched'][k]['mae'] for n in trials)}
        Path('expanded-'+group+'-scores.json').write_text(json.dumps(rows,indent=1,allow_nan=False))
        print(group,s['expanded'])
    Path('expanded-summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))

if __name__=='__main__':
    summarize()
