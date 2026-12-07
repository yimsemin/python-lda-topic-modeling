"""원본 XLSX를 보호하는 로컬 LDA 실행 진입점."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from hashlib import file_digest
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import traceback


ROOT = Path(__file__).resolve().parent


def sha256(path):
    with path.open('rb') as source:
        return file_digest(source, 'sha256').hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='원본 XLSX')
    parser.add_argument('--output', required=True, type=Path, help='아직 존재하지 않는 결과 폴더')
    parser.add_argument('--sheet', help='원문 시트 이름. 생략 시 첫 시트')
    parser.add_argument('--text-column', default='article', help='본문 열 이름')
    parser.add_argument('--stopwords', type=Path, help='사용자 불용어 파일')
    parser.add_argument('--min-word-count', type=int, default=10, help='이 값 이하로 등장한 단어 제거')
    parser.add_argument('--seed', type=int, default=4190)
    parser.add_argument('--repeat', type=int, help='최종 모델 반복 횟수. 기본 2회')
    parser.add_argument('--date-column', help='날짜 열 이름. 지정하면 모델별 Hot/Cold 분석 실행')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--explore', nargs='+', type=int, metavar='K', help='비교할 토픽 수 후보')
    mode.add_argument('--topics', type=int, metavar='K', help='최종 모델의 토픽 수')
    args = parser.parse_args()

    if args.input.suffix.lower() != '.xlsx' or not args.input.is_file():
        parser.error('--input에 읽을 수 있는 XLSX 파일을 지정하세요.')
    if args.stopwords is not None and not args.stopwords.is_file():
        parser.error('--stopwords에 읽을 수 있는 파일을 지정하세요.')
    if args.min_word_count < 0:
        parser.error('--min-word-count는 0 이상이어야 합니다.')
    if args.explore is not None:
        if args.repeat is not None:
            parser.error('--repeat는 --topics와 함께 사용하세요.')
        if args.date_column is not None:
            parser.error('--date-column은 --topics와 함께 사용하세요.')
        args.explore = sorted(set(args.explore))
    args.repeat = 2 if args.repeat is None else args.repeat
    if min(args.explore or [args.topics]) < 2 or args.repeat < 1:
        parser.error('토픽 수는 2 이상, 반복 횟수는 1 이상이어야 합니다.')
    last_seed = args.seed if args.explore else args.seed + args.repeat - 1
    if args.seed < 0 or last_seed >= 2**32:
        parser.error('모델에 쓰이는 모든 시드는 0 이상 2**32 미만이어야 합니다.')
    return parser, args


def write_manifest(output, manifest):
    target = output / 'run.json'
    temporary = output / '.run.json.tmp'
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(target)


def analyze(args, output, manifest):
    # pyplot을 불러오기 전에 설정하고 그래프 캐시도 실행 폴더에 격리한다.
    os.environ['MPLBACKEND'] = 'Agg'
    os.environ['MPLCONFIGDIR'] = str(output / '.matplotlib')
    import pandas as pd
    import run_analysis as analysis
    from util.token_parser import parse_tokenized_series

    workbook = output / 'working.xlsx'
    stopwords = output / 'stopwords.txt'
    font = ROOT / 'font' / 'NanumGothic.ttf'
    shutil.copyfile(args.input, workbook)
    if args.stopwords is not None:
        shutil.copyfile(args.stopwords, stopwords)
    input_hash = sha256(workbook)
    code_files = sorted([*ROOT.glob('*.py'), *(ROOT / 'util').glob('*.py')])
    with pd.ExcelFile(workbook) as excel:
        sheet = excel.sheet_names[0] if args.sheet is None else args.sheet
        if sheet not in excel.sheet_names:
            raise ValueError('원문 시트가 XLSX에 없습니다.')
        prep_sheet = 'preprocessed'
        existing_sheets = {name.casefold() for name in excel.sheet_names}
        suffix = 1
        while prep_sheet.casefold() in existing_sheets:
            prep_sheet = f'preprocessed_{suffix}'
            suffix += 1
        source = excel.parse(sheet)
    if args.text_column not in source.columns or source.empty:
        raise ValueError('원문 시트에 지정한 본문 열과 데이터 행이 있어야 합니다.')
    if args.date_column is not None:
        if args.date_column not in source.columns:
            raise ValueError('원문 시트에 지정한 날짜 열이 없습니다.')
        # 모델을 만들기 전에 날짜 열 오류를 알린다.
        from lda_hot_and_cold import _get_date_series
        if _get_date_series(source[args.date_column], log=False).nunique() < 2:
            raise ValueError('날짜 열에 해석할 수 있는 서로 다른 날짜가 2개 이상 필요합니다.')

    result = output / 'results'
    tasks = [1, 2, 3] if args.explore else [1, 4]
    setting = analysis._setting()
    setting.update(
        tasks=tasks, xlsx_name=str(workbook), raw_sheet_name=sheet,
        text_column_name=args.text_column, preprocessed_sheet_name=prep_sheet,
        stopwordlist_location=str(stopwords), result_dir=str(result),
        result_model_dir=str(result / 'model'),
        empty_document_csv_name=str(result / 'preprocessing_empty_documents.csv'),
        frequency_csv_name=str(result / 'frequency_analysis.csv'),
        word_cloud_name=str(result / 'word_cloud.png'), word_cloud_font=str(font),
        preprocessing_min_word_count=args.min_word_count, frequency_min_word_count=0,
        random_state=args.seed, task_repeat=args.repeat, topic_number_list=args.explore,
        save_explore_html=False, save_explore_topic_detail=False,
        reuse_saved_corpus=False, reuse_saved_model=False,
    )
    if args.topics is not None:
        setting['num_topics'] = args.topics
    if args.date_column is not None:
        setting['time_column_name'] = args.date_column
    manifest.update(
        input_sha256=input_hash, stopwords_sha256=sha256(stopwords) if stopwords.exists() else None,
        font_sha256=sha256(font), settings=setting,
        code_sha256={path.relative_to(ROOT).as_posix(): sha256(path) for path in code_files},
        dependencies={item.metadata['Name']: item.version for item in distributions()},
    )
    write_manifest(output, manifest)

    analysis.run_analysis({**setting, 'tasks': [1]})
    prepared = pd.read_excel(workbook, sheet_name=prep_sheet)
    indices = list(range(len(source)))
    if list(prepared.columns[1:]) != [args.text_column] or prepared.iloc[:, 0].tolist() != indices:
        raise ValueError('전처리 결과와 원문 행을 대응시킬 수 없습니다.')
    has_tokens = parse_tokenized_series(prepared[args.text_column]).map(bool)
    rows = [index + 2 for index in indices]
    pd.DataFrame({
        'document_id': [f'{input_hash}:{sheet}:{row}' for row in rows],
        'sheet': sheet, 'excel_row': rows, 'topic_table_index': indices,
        'has_tokens': has_tokens,
    }).to_csv(output / 'documents.csv', index=False)
    manifest.update(document_count=len(rows), empty_document_count=int((~has_tokens).sum()))
    write_manifest(output, manifest)
    if not has_tokens.any():
        raise ValueError('전처리 이후 분석할 단어가 없습니다.')
    if args.topics is not None:
        from pyLDAvis import urls

        assets = result / 'assets'
        assets.mkdir()
        html_options = {'template_type': 'simple'}
        for option, installed in (('d3_url', urls.D3_LOCAL), ('ldavis_url', urls.LDAVIS_LOCAL),
                                  ('ldavis_css_url', urls.LDAVIS_CSS_LOCAL)):
            asset = assets / Path(installed).name
            shutil.copyfile(installed, asset)
            html_options[option] = asset.relative_to(result).as_posix()
        setting['html_options'] = html_options
    analysis.run_analysis({**setting, 'tasks': tasks[1:]})
    if args.topics is not None:
        from lda import get_lda_model_name

        for seed in range(args.seed, args.seed + args.repeat):
            model = get_lda_model_name(args.topics, seed)
            table = pd.read_csv(result / f'{model}_topic_table.csv', index_col=0)
            if table.index.tolist() != indices:
                raise ValueError('문서별 토픽 분포와 원문 행을 대응시킬 수 없습니다.')
    if args.date_column is not None:
        run_hot_and_cold(args, result, source[args.date_column], has_tokens)


def run_hot_and_cold(args, result, dates, has_tokens):
    from gensim import corpora
    from gensim.models import LdaModel
    from lda import get_lda_model_name
    from lda_hot_and_cold import _get_date_series, lda_hot_and_cold

    corpus = corpora.MmCorpus(str(result / 'corpus'))
    # 빈 문서는 날짜를 비워 회귀분석에서 제외한다.
    dates = _get_date_series(dates).where(has_tokens)
    for seed in range(args.seed, args.seed + args.repeat):
        model = get_lda_model_name(args.topics, seed)
        # 토픽 번호는 모델마다 다르므로 결과를 모델별 폴더에 나눈다.
        lda_hot_and_cold(
            {'column_name_seq': args.date_column, 'result_dir': str(result / model)},
            lda_model=LdaModel.load(str(result / 'model' / model)), corpus=corpus, time_series=dates,
        )


def main():
    parser, args = parse_args()
    output = args.output.absolute()
    try:
        output.mkdir(parents=True)
    except OSError as error:
        parser.error(f'새 결과 폴더를 만들 수 없습니다 ({error}).')

    manifest = {
        'status': 'running', 'python': platform.python_version(), 'platform': platform.platform(),
        'started_at': datetime.now(timezone.utc).isoformat(),
    }
    write_manifest(output, manifest)
    with (output / 'run.log').open('w', encoding='utf-8', buffering=1) as log:
        try:
            with redirect_stdout(log), redirect_stderr(log):
                analyze(args, output, manifest)
        except (Exception, KeyboardInterrupt) as error:
            traceback.print_exc(file=log)
            manifest.update(status='failed', error_type=type(error).__name__)
        else:
            manifest['status'] = 'succeeded'
    manifest['finished_at'] = datetime.now(timezone.utc).isoformat()
    write_manifest(output, manifest)
    if manifest['status'] == 'failed':
        print(f'분석에 실패했습니다. {output / "run.log"}에서 원인을 확인하세요.', file=sys.stderr)
        return 1
    print(f'분석 결과를 저장했습니다. {output / "run.json"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
