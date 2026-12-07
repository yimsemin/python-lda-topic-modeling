"""로컬 진입점의 입력 보호와 결과 연결을 확인한다."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / 'test' / 'input'


class LocalAnalysisSmokeTest(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.workspace = Path(workspace.name)

    def run_local(self, source, output, *options, expected_code=0):
        process = subprocess.run(
            [sys.executable, "-X", "utf8", str(ROOT / 'run_analysis_local.py'), '--input', str(source),
             '--output', str(output), *options],
            cwd=self.workspace, encoding="utf-8", capture_output=True, check=False, timeout=300,
        )
        log = output / 'run.log'
        self.assertEqual(process.returncode, expected_code,
                         log.read_text(encoding='utf-8') if log.exists() else process.stderr)

    def read_manifest(self, output):
        return json.loads((output / 'run.json').read_text(encoding='utf-8'))

    def test_sample_exploration_and_fit(self):
        source = SAMPLE / 'data.xlsx'
        original = source.read_bytes()
        # 웹 UI의 기본 결과 이름이 한글이므로 한글 경로에서 확인한다.
        explore = self.workspace / '탐색-결과'
        fit = self.workspace / '모델-결과'
        stopwords = ('--stopwords', str(SAMPLE / 'stopwordlist.txt'))
        self.run_local(source, explore, *stopwords, '--explore', '3', '4')
        self.run_local(source, fit, *stopwords, '--topics', '3', '--date-column', 'date')
        self.assertEqual(source.read_bytes(), original)

        for output in (explore, fit):
            manifest = self.read_manifest(output)
            self.assertEqual(manifest['status'], 'succeeded')
            self.assertEqual(manifest['document_count'], 140)
            self.assertFalse(manifest['settings']['reuse_saved_corpus'])
            self.assertFalse(manifest['settings']['reuse_saved_model'])
        metrics = pd.read_csv(explore / 'results' / 'lda__explore_topic_number.csv')
        # 기존 결과의 후보 ID를 후처리에서도 그대로 사용한다.
        self.assertEqual(metrics['topic number'].tolist(), ['topic3', 'topic4'])
        self.assertTrue(metrics[['Perplexity', 'Coherence']].notna().all().all())
        self.assertTrue((explore / 'results' / 'lda__perplexity_value.png').is_file())
        mapping = pd.read_csv(fit / 'documents.csv')
        self.assertEqual(mapping['excel_row'].tolist(), list(range(2, 142)))
        self.assertEqual(mapping['document_id'].nunique(), 140)
        self.assertEqual(mapping['document_id'].tolist(),
                         pd.read_csv(explore / 'documents.csv')['document_id'].tolist())
        for seed in (4190, 4191):
            prefix = fit / 'results' / f'lda_k_3_rd_{seed}'
            table = pd.read_csv(prefix.with_name(prefix.name + '_topic_table.csv'), index_col=0)
            self.assertEqual(table.index.tolist(), mapping['topic_table_index'].tolist())
            trend = pd.read_csv(prefix / 'hot_and_cold.csv')
            self.assertEqual(trend['y'].tolist(), ['topic0', 'topic1', 'topic2'])
            self.assertEqual(len(pd.read_csv(prefix / 'time_and_theta.csv')), 140)
            self.assertTrue((prefix / 'hot_and_cold.png').is_file())
            html = prefix.with_suffix('.html').read_text(encoding='utf-8')
            self.assertNotIn('https://', html)
            for name in ('d3.v5.min.js', 'ldavis.v3.0.0.js', 'ldavis.v1.0.0.css'):
                self.assertIn(f'"assets/{name}"', html)
                self.assertTrue((fit / 'results' / 'assets' / name).is_file())

    def test_failure_retry_and_changed_input(self):
        source = self.workspace / 'sample.xlsx'
        failed = self.workspace / 'failed'
        retried = self.workspace / 'retried'
        pd.DataFrame({'article': ['!!!']}).to_excel(source, sheet_name='preprocessed', index=False)
        original = source.read_bytes()
        self.run_local(source, failed, '--topics', '2', expected_code=1)
        self.assertEqual(source.read_bytes(), original)
        failure = self.read_manifest(failed)
        self.assertEqual(failure['status'], 'failed')
        self.assertEqual(failure['empty_document_count'], 1)
        self.assertFalse((failed / 'results' / 'model').exists())
        previous_manifest = (failed / 'run.json').read_bytes()

        pd.DataFrame({'article': ['납기 지연 배송', None, '결제 오류 환불', '결제 승인 배송'],
                      'date': [20260701, 20260702, 20260801, 20260901]}).to_excel(
            source, sheet_name='preprocessed', index=False,
        )
        self.run_local(source, failed, '--topics', '2', expected_code=2)
        self.assertEqual((failed / 'run.json').read_bytes(), previous_manifest)
        self.run_local(source, retried, '--topics', '2', '--repeat', '1', '--min-word-count', '0',
                       '--date-column', 'date')
        retry = self.read_manifest(retried)
        self.assertEqual(retry['status'], 'succeeded')
        self.assertNotEqual(retry['input_sha256'], failure['input_sha256'])
        self.assertNotEqual(retry['settings']['preprocessing_min_word_count'],
                            failure['settings']['preprocessing_min_word_count'])
        self.assertEqual(retry['settings']['preprocessed_sheet_name'], 'preprocessed_1')
        mapping = pd.read_csv(retried / 'documents.csv')
        self.assertEqual(mapping['excel_row'].tolist(), [2, 3, 4, 5])
        self.assertEqual(mapping['has_tokens'].tolist(), [True, False, True, True])
        theta = pd.read_csv(retried / 'results' / 'lda_k_2_rd_4190' / 'time_and_theta.csv')
        self.assertEqual(theta['date'].isna().tolist(), [False, True, False, False])


if __name__ == '__main__':
    unittest.main()
