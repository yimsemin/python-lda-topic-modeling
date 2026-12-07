import json
from pathlib import Path
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'app'))
import server  # noqa: E402


class WebSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.http = ThreadingHTTPServer(('127.0.0.1', 0), server.Handler)
        threading.Thread(target=cls.http.serve_forever, daemon=True).start()
        cls.base = f'http://127.0.0.1:{cls.http.server_port}'

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()
        cls.http.server_close()

    def request(self, path, data=None, headers=None):
        request = Request(self.base + path, data=data, headers=headers or {})
        try:
            with urlopen(request) as response:
                return response.status, response.read()
        except HTTPError as error:
            return error.code, error.read()

    def test_pages_and_rejections(self):
        self.assertEqual(self.request('/')[0], 200)
        self.assertEqual(self.request('/api/files', headers={'Host': 'example.com'})[0], 403)
        self.assertEqual(self.request('/output/../README.md')[0], 404)
        self.assertEqual(self.request('/api/sheets/../README.md')[0], 404)
        # 형식이 단순 요청인 POST와 잘못된 실행 이름은 거절한다.
        self.assertEqual(self.request('/api/runs', b'{}', {'Content-Type': 'text/plain'})[0], 404)
        status, body = self.request('/api/runs', json.dumps({'name': '../x'}).encode(),
                                    {'Content-Type': 'application/json'})
        self.assertEqual(status, 400)
        self.assertIn('error', json.loads(body))


    def test_stop_with_korean_name(self):
        stopped = []
        original, server.stop_run = server.stop_run, lambda name: stopped.append(name) or True
        self.addCleanup(setattr, server, 'stop_run', original)
        self.request('/api/runs/%ED%95%9C%EA%B8%80/stop', b'{}', {'Content-Type': 'application/json'})
        self.assertEqual(stopped, ['한글'])

    def test_sheet_columns(self):
        sheets = server.list_sheets(Path(__file__).resolve().parent / 'input' / 'data.xlsx')
        self.assertIn('article', sheets[0]['columns'])
        self.assertIn('date', sheets[0]['columns'])


if __name__ == '__main__':
    unittest.main()
