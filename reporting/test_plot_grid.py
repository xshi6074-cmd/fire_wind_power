"""Behavior checks use synthetic values, never experimental evidence."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from plot_grid import load, FIELDS


class GridTests(unittest.TestCase):
    def fixture(self):
        cfg = dict(title='合成测试', protocol='test-only', farms=['F'], D=[7], H=[6],
                   baseline='b', methods=[dict(id='b',label='基线',color='blue'),
                                          dict(id='v',label='变体',color='orange')])
        rows = [dict(target=t,farm='F',D=7,H=6,method=m,seed='42',status='scored',
                     value=1,n=10,comparison_id=t+'-same-mask',record='synthetic-test')
                for t in ('wind','power') for m in ('b','v')]
        return cfg, rows

    def run_load(self, rows):
        cfg, _ = self.fixture()
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp); (p/'figure.json').write_text(json.dumps(cfg),encoding='utf-8')
            with (p/'scores.csv').open('w',newline='',encoding='utf-8') as stream:
                w=csv.DictWriter(stream,fieldnames=sorted(FIELDS));w.writeheader();w.writerows(rows)
            return load(p/'figure.json',p/'scores.csv')

    def test_both_targets_and_same_pair(self):
        _, rows = self.fixture(); self.assertEqual(len(self.run_load(rows)[1]),4)

    def test_reject_missing_power_and_duplicate(self):
        _, rows = self.fixture()
        with self.assertRaises(ValueError): self.run_load(rows[:-1])
        with self.assertRaises(ValueError): self.run_load(rows+[rows[0]])

    def test_reject_nonfinite_and_different_population(self):
        for field,value in [('value','nan'),('value','inf'),('n',9),('comparison_id','different'),('seed','43')]:
            _, rows = self.fixture();rows[-1][field]=value
            with self.subTest(field=field,value=value), self.assertRaises(ValueError):self.run_load(rows)

    def test_missing_is_explicit_and_never_zero(self):
        _, rows = self.fixture();rows[-1].update(status='failed',value='')
        self.run_load(rows)
        rows[-1]['value']='0'
        with self.assertRaises(ValueError):self.run_load(rows)


if __name__ == '__main__':unittest.main()
