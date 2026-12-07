"""기존 CLI(run_analysis_local.py) 위에 얹은 로컬 웹 UI 서버. 127.0.0.1에만 바인딩한다."""

import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import subprocess
import sys
import threading
from urllib.parse import unquote, urlparse
import webbrowser

ROOT = Path(__file__).resolve().parent.parent
WEB = Path(__file__).resolve().parent / 'web'
INPUT = ROOT / 'input'
OUTPUT = ROOT / 'output'
HOST = '127.0.0.1'
NAME = re.compile(r'[\w-]{1,60}')  # 결과 폴더 이름. 경로 구분자와 공백을 허용하지 않는다.
MAX_UPLOAD = 200 * 1024 * 1024
UNREADABLE = 'XLSX를 읽을 수 없습니다. 암호를 풀고 엑셀에서 .xlsx로 다시 저장해 주세요.'

lock = threading.Lock()
current = {'name': None, 'process': None}


def read_manifest(run):
    try:
        return json.loads((run / 'run.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def running_name():
    process = current['process']
    return current['name'] if process is not None and process.poll() is None else None


def safe_child(base, relative):
    target = (base / relative).resolve()
    return target if target.is_relative_to(base.resolve()) else None


def list_files():
    if not INPUT.is_dir():
        return {'xlsx': [], 'stopwords': []}
    names = sorted(path.name for path in INPUT.iterdir() if path.is_file())
    return {
        'xlsx': [n for n in names if n.lower().endswith('.xlsx') and not n.startswith('~$')],
        'stopwords': [n for n in names if n.lower().endswith('.txt') and not n.endswith('.example.txt')],
    }


def list_sheets(path):
    """화면의 선택 목록에 쓸 시트 이름과 첫 행의 열 이름."""
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=True)
    try:
        return [{'name': sheet.title,
                 'columns': [v for v in next(sheet.iter_rows(max_row=1, values_only=True), ())
                             if isinstance(v, str)]}
                for sheet in book.worksheets]
    finally:
        book.close()


def failure_reason(run):
    try:
        text = (run / 'run.log').read_text(encoding='utf-8', errors='replace')
    except OSError:
        return None
    found = re.findall(r'^(?:[\w.]*(?:Error|Exception)): (.+)$', text, re.MULTILINE)
    return found[-1] if found else None


def list_runs():
    active = running_name()
    runs = []
    for run in sorted(OUTPUT.glob('*/run.json'), key=lambda p: p.stat().st_mtime, reverse=True):
        manifest = read_manifest(run.parent)
        status = manifest.get('status', 'unknown')
        if status == 'running' and run.parent.name != active:
            status = 'interrupted'  # 서버 밖에서 중단되어 running으로 남은 실행
        settings = manifest.get('settings', {})
        runs.append({
            'name': run.parent.name, 'status': status, 'started_at': manifest.get('started_at'),
            'mode': 'explore' if 3 in settings.get('tasks', []) else 'topics',
            'candidates': settings.get('topic_number_list'),
            'documents': manifest.get('document_count'), 'empty_documents': manifest.get('empty_document_count'),
            'error': failure_reason(run.parent) if status == 'failed' else None,
        })
    return runs


def start_run(options):
    name = str(options.get('name', ''))
    if not NAME.fullmatch(name):
        return HTTPStatus.BAD_REQUEST, '결과 폴더 이름은 글자·숫자·_·-만 60자까지 쓸 수 있습니다.'
    command = [sys.executable, str(ROOT / 'run_analysis_local.py'), '--output', str(OUTPUT / name)]
    files = list_files()
    source = options.get('input')
    if source not in files['xlsx']:
        return HTTPStatus.BAD_REQUEST, 'input/ 폴더에 있는 XLSX 파일을 선택하세요.'
    command += ['--input', str(INPUT / source)]
    stopwords = options.get('stopwords')
    if stopwords:
        if stopwords not in files['stopwords']:
            return HTTPStatus.BAD_REQUEST, '불용어 파일을 input/ 폴더에서 선택하세요.'
        command += ['--stopwords', str(INPUT / stopwords)]
    try:
        if options.get('sheet'):
            command += ['--sheet', str(options['sheet'])]
        if options.get('text_column'):
            command += ['--text-column', str(options['text_column'])]
        command += ['--min-word-count', str(int(options.get('min_word_count', 10)))]
        command += ['--seed', str(int(options.get('seed', 4190)))]
        if options.get('mode') == 'explore':
            command += ['--explore', *(str(int(k)) for k in options['topics'])]
        elif options.get('mode') == 'topics':
            command += ['--topics', str(int(options['topics'])), '--repeat', str(int(options.get('repeat', 2)))]
            if options.get('date_column'):
                command += ['--date-column', str(options['date_column'])]
        else:
            return HTTPStatus.BAD_REQUEST, '실행 방식을 선택하세요.'
    except (KeyError, TypeError, ValueError):
        return HTTPStatus.BAD_REQUEST, '숫자 입력값을 확인하세요.'
    with lock:
        if running_name():
            return HTTPStatus.CONFLICT, f'이미 실행 중인 분석({running_name()})이 있습니다.'
        if (OUTPUT / name).exists():
            return HTTPStatus.CONFLICT, '같은 이름의 결과 폴더가 있습니다. 새 이름을 쓰세요.'
        OUTPUT.mkdir(exist_ok=True)
        # CLI가 잘못된 인자를 거절하면 결과 폴더 없이 종료되므로 오류 출력을 그대로 되돌려 준다.
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding='utf-8', errors='replace')
        current.update(name=name, process=process)
    try:
        output, _ = process.communicate(timeout=3)
    except subprocess.TimeoutExpired:
        return HTTPStatus.OK, name
    return HTTPStatus.BAD_REQUEST, output.strip() or '실행을 시작하지 못했습니다.'


def stop_run(name):
    with lock:
        process = current['process']
        if running_name() != name:
            return False
        process.terminate()
    return True


class Handler(BaseHTTPRequestHandler):
    server_version = 'LocalLDA'

    def log_message(self, *args):
        pass

    def reply(self, status, body=b'', content_type='application/json; charset=utf-8'):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(body)

    def error(self, status, message):
        self.reply(status, {'error': message})

    def allowed(self):
        # DNS rebinding 방지: 로컬 주소로 접속한 요청만 받는다.
        host = self.headers.get('Host', '').rsplit(':', 1)[0]
        return host in ('127.0.0.1', 'localhost')

    def do_GET(self):
        if not self.allowed():
            return self.error(HTTPStatus.FORBIDDEN, '허용되지 않은 주소입니다.')
        path = unquote(urlparse(self.path).path)
        if path in ('/', '/index.html'):
            return self.reply(HTTPStatus.OK, (WEB / 'index.html').read_bytes(), 'text/html; charset=utf-8')
        if path == '/api/files':
            return self.reply(HTTPStatus.OK, list_files())
        if path == '/api/runs':
            return self.reply(HTTPStatus.OK, list_runs())
        if path.startswith('/api/sheets/'):
            name = path[len('/api/sheets/'):]
            if name not in list_files()['xlsx']:
                return self.error(HTTPStatus.NOT_FOUND, '파일이 없습니다.')
            try:
                return self.reply(HTTPStatus.OK, list_sheets(INPUT / name))
            except Exception:  # 손상·암호화 파일은 openpyxl이 여러 종류의 예외를 낸다.
                return self.error(HTTPStatus.BAD_REQUEST, UNREADABLE)
        match = re.fullmatch(r'/api/runs/([\w-]+)/log', path)
        if match:
            log = OUTPUT / match.group(1) / 'run.log'
            text = log.read_text(encoding='utf-8', errors='replace')[-20000:] if log.is_file() else ''
            return self.reply(HTTPStatus.OK, text.encode('utf-8'), 'text/plain; charset=utf-8')
        match = re.fullmatch(r'/api/runs/([\w-]+)/files', path)
        if match:
            results = OUTPUT / match.group(1) / 'results'
            files = sorted(p.relative_to(OUTPUT).as_posix() for p in results.rglob('*')
                           if p.is_file() and 'model' not in p.relative_to(results).parts[:1]) if results.is_dir() else []
            return self.reply(HTTPStatus.OK, files)
        if path.startswith('/output/'):
            target = safe_child(OUTPUT, path[len('/output/'):])
            if target is None or not target.is_file():
                return self.error(HTTPStatus.NOT_FOUND, '파일이 없습니다.')
            kind = mimetypes.guess_type(target.name)[0] or 'application/octet-stream'
            body = target.read_bytes()
            if target.suffix.lower() == '.csv':
                # 엑셀에서 한글이 깨지지 않도록 내려받는 사본에만 BOM을 붙인다. 저장된 파일은 그대로다.
                body, kind = b'\xef\xbb\xbf' + body, 'text/csv; charset=utf-8'
            return self.reply(HTTPStatus.OK, body, kind)
        self.error(HTTPStatus.NOT_FOUND, '없는 주소입니다.')

    def do_POST(self):
        # 단순 요청이 아닌 Content-Type만 받아 다른 사이트의 폼 전송(CSRF)을 막는다.
        if not self.allowed():
            return self.error(HTTPStatus.FORBIDDEN, '허용되지 않은 주소입니다.')
        path = unquote(urlparse(self.path).path)
        length = int(self.headers.get('Content-Length') or 0)
        kind = self.headers.get('Content-Type', '').split(';')[0]
        if length > MAX_UPLOAD:
            return self.error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, '파일이 너무 큽니다.')
        body = self.rfile.read(length)
        if path == '/api/runs' and kind == 'application/json':
            try:
                options = json.loads(body)
            except ValueError:
                return self.error(HTTPStatus.BAD_REQUEST, '요청 형식이 올바르지 않습니다.')
            status, message = start_run(options if isinstance(options, dict) else {})
            return self.reply(status, {'name': message} if status == HTTPStatus.OK else {'error': message})
        match = re.fullmatch(r'/api/runs/([\w-]+)/stop', path)
        if match and kind == 'application/json':
            ok = stop_run(match.group(1))
            return self.reply(HTTPStatus.OK if ok else HTTPStatus.CONFLICT, {'stopped': ok})
        if path == '/api/upload' and kind == 'application/octet-stream':
            name = Path(unquote(self.headers.get('X-File-Name', ''))).name
            if not re.fullmatch(r'[^\\/:*?"<>|]+\.(xlsx|txt)', name, re.IGNORECASE):
                return self.error(HTTPStatus.BAD_REQUEST, 'XLSX 또는 TXT 파일만 올릴 수 있습니다.')
            INPUT.mkdir(exist_ok=True)
            target = INPUT / name
            if target.exists():  # 사용자 데이터는 덮어쓰지 않는다.
                return self.error(HTTPStatus.CONFLICT, 'input/에 같은 이름의 파일이 있습니다. 이름을 바꿔 올리세요.')
            target.write_bytes(body)
            if target.suffix.lower() == '.xlsx':
                try:
                    list_sheets(target)
                except Exception:  # 방금 올린 사본만 지워 같은 이름으로 다시 올릴 수 있게 한다.
                    target.unlink()
                    return self.error(HTTPStatus.BAD_REQUEST, UNREADABLE)
            return self.reply(HTTPStatus.OK, {'name': name})
        self.error(HTTPStatus.NOT_FOUND, '없는 주소입니다.')


def main():
    server = None
    for port in range(8765, 8775):
        try:
            server = ThreadingHTTPServer((HOST, port), Handler)
            break
        except OSError:
            continue
    if server is None:
        sys.exit('사용 가능한 포트를 찾지 못했습니다.')
    url = f'http://{HOST}:{server.server_port}/'
    print(f'로컬 웹 UI: {url}  (종료: Ctrl+C)')
    if '--no-browser' not in sys.argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        process = current['process']
        if process is not None and process.poll() is None:
            process.terminate()
        server.server_close()


if __name__ == '__main__':
    main()
