# python-lda-topic-modeling

한국어 토픽모델링(Topic Modeling)을 위한 Python 코드입니다. 모델링에는 [Gensim](https://github.com/piskvorky/gensim)을, 한국어 텍스트 처리에는 [kiwipiepy](https://github.com/bab2min/kiwipiepy)를 사용합니다.
또한 워드클라우드 한글 렌더링을 위해 `font/NanumGothic.ttf`를 포함하며, 라이선스 전문은 `font/OFL.txt`를 참조합니다.

> **유지보수 상태: 안정(stable).** 새 기능은 추가하지 않으며 버그, 보안, 실행환경 호환성 문제만 고칩니다. 핵심 라이브러리인 Gensim도 [stable maintenance mode](https://github.com/piskvorky/gensim#readme)입니다.

코드는 [MIT 라이선스](LICENSE)를 따릅니다. 글꼴과 설치되는 패키지에는 각자의 라이선스가 적용됩니다.

실행 방법은 세 가지입니다.

| 방법 | 알맞은 경우 |
| --- | --- |
| [로컬 웹 UI](#로컬-웹-ui) | 코드를 수정하지 않고 화면에서 분석 |
| [로컬 CLI](#원본을-보존하는-로컬-cli) | 명령어·에이전트로 자동 실행, 원본 보존 |
| [`run_analysis.py`](#3-run_analysispy-실행) | `_setting()`을 고쳐 단계와 설정을 세밀하게 조정 |

## 1. 실행환경

### Windows 초기 설정

GitHub ZIP을 다운로드해 압축을 푼 뒤 `initial_setting.bat`을 실행하여 실행환경을 만들 수 있습니다.

이 스크립트는 Windows 기본 도구인 `curl.exe`와 `tar.exe`로 `uv`를 `.runtime/uv`에 내려받고, `.python-version`의 Python 버전으로 프로젝트 내부 Python과 `.venv`를 만든 뒤, `requirements.txt`의 패키지를 설치합니다. 관리자 권한, 전역 PATH 변경, 시스템 Python 설치를 요구하지 않습니다.

재설치가 필요할 경우 `.venv` 및 `.runtime` 폴더를 삭제한 뒤 다시 실행합니다.

### macOS 수동 설정

GitHub ZIP을 다운로드해 압축을 푼 뒤 해당 폴더로 이동합니다.

```bash
cd ~/Downloads/python-lda-topic-modeling
```

가상환경을 설정합니다. 필요한 Python 버전은 `.python-version`에서 확인합니다. 현재는 Python 3.13이며, 3.14 이상에서는 `gensim`이 제공하는 설치 파일이 없어 설치되지 않습니다. `python3.13`이 없다면 [python.org](https://www.python.org/downloads/)에서 설치합니다.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
mkdir -p input output
```

### 가상환경 내 코드 실행

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python run_analysis.py
```

Windows 명령 프롬프트(cmd):

```bat
.venv\Scripts\activate.bat
python run_analysis.py
```

macOS 터미널(terminal):

```bash
source .venv/bin/activate
python run_analysis.py
```

## 2. 입력 파일 준비

- 엑셀 파일(`.xlsx`)은 한 행에 문서 하나가 들어가는 형태로 준비합니다.
- 원문 시트에는 분석 대상 문서 열이 있어야 합니다. 기본 열 이름은 `article`입니다.
- 시계열 분석을 할 경우 원문 시트에 날짜 열도 준비합니다. 기본 열 이름은 `date`입니다.
- 날짜는 엑셀 날짜 서식, serial date, `YYYYMMDD`, `YYMMDD`, `YYYY-MM-DD`, `YYYY/MM/DD` 형식을 지원합니다.
- 사용자 정의 불용어는 `input/stopwordlist.example.txt`를 참고해 `input/stopwordlist.txt`에 작성합니다. 한 줄에 `단어/품사` 형식으로 쓰며, 품사를 생략하면 `NNG`로 처리합니다.
- `input/`과 `output/`의 사용자 파일은 Git에 포함되지 않습니다. 다른 PC로 이동하거나 프로젝트를 다시 설치하기 전에 직접 백업합니다.

## 3. run_analysis.py 실행

`run_analysis.py`의 `_setting()`에서 입력, 출력, 전처리, 토픽 수 탐색, 최종 모델, 캐시 설정을 한 번에 관리합니다.

`tasks`에 적힌 번호에 따라 `preprocessing.py`, `frequency_analysis.py`, `lda_explore_topic_number.py`, `lda.py`, `lda_hot_and_cold.py`의 기능이 차례대로 실행됩니다.

`tasks`에는 실행할 작업 번호를 순서대로 넣습니다.

| 번호 | 실행 작업 |
| --- | --- |
| `1` | 전처리 |
| `2` | 빈도분석 |
| `3` | 토픽 개수 탐색 |
| `4` | 선택한 토픽 수로 LDA 모델 반복 생성 |
| `5` | 선택한 LDA 모델로 Hot/Cold 시계열 분석 |

예를 들어 전처리만 실행하려면 `tasks`를 `[1]`로 두고, 전처리 후 토픽 수 탐색까지 이어서 실행하려면 `[1, 2, 3]`처럼 둡니다.

자주 수정하는 설정값은 아래와 같습니다.

| 설정값 | 의미 |
| --- | --- |
| `tasks` | 실행할 작업 번호 목록입니다. 처음에는 `[1]`로 전처리만 확인하는 것을 권장합니다. |
| `xlsx_name` | 분석할 엑셀 파일 경로입니다. 기본값은 `input/data.xlsx`입니다. |
| `raw_sheet_name` | 원문이 들어 있는 시트입니다. `0`이면 가장 왼쪽 시트를 사용합니다. |
| `text_column_name` | 분석할 본문 열 이름입니다. 기본값은 `article`입니다. |
| `stopwordlist_location` | 사용자 불용어 파일 경로입니다. 기본값은 `input/stopwordlist.txt`입니다. |
| `preprocessing_min_word_count` | 너무 적게 등장한 단어를 제거하는 기준입니다. |
| `topic_number_start`, `topic_number_end` | 토픽 수 후보를 탐색할 범위입니다. |
| `num_topics` | 최종 모델을 만들 때 사용할 토픽 수입니다. |
| `reuse_saved_corpus`, `reuse_saved_model` | 이전 실행 결과를 재사용할지 정합니다. 입력이나 전처리 기준을 바꿨다면 `False`로 두거나 기존 결과 폴더를 비웁니다. |

설정한 뒤 [가상환경 내 코드 실행](#가상환경-내-코드-실행)의 명령으로 실행합니다.

### 원본을 보존하는 로컬 CLI

가상환경을 활성화한 뒤 아래 두 명령을 순서대로 실행하세요. 첫 명령으로 빈도와 토픽 수 후보별 지표를 비교하고, 두 번째 명령의 `--topics`에 검토해서 고른 값을 넣습니다. 예제에서는 후보 3·4개 중 3개를 지정합니다.

```sh
python run_analysis_local.py --input test/input/data.xlsx --stopwords test/input/stopwordlist.txt --output output/sample-explore --explore 3 4
python run_analysis_local.py --input test/input/data.xlsx --stopwords test/input/stopwordlist.txt --output output/sample-fit --topics 3
```

- 토픽 수 탐색은 지표와 빈도를 확인하는 단계입니다. 여러 후보를 깊게 비교하려면 후보별로 `--topics`를 실행하고 대표 문서를 읽어 보세요.
- 첫 원문 시트와 `article` 열이 기본값입니다. `--sheet`와 `--text-column`으로 바꿀 수 있습니다. `--stopwords`를 생략하면 Kiwi 기본 불용어를 사용합니다. 빈 행이 많거나 문서가 짧으면 `--min-word-count`와 불용어를 조정해 새 폴더에서 재실행하세요.
- `--topics`는 기본적으로 시드 4190과 4191로 모델 두 개를 생성합니다. `--seed`, `--repeat`으로 조정합니다. 토픽 번호는 시드마다 달라질 수 있으므로, 상위 단어와 대표 문서가 비슷한 토픽끼리 비교합니다.
- `working.xlsx`에 전처리 시트가 추가됩니다. `run.json`은 입력·불용어의 SHA-256, 실행 설정·코드·의존성 및 상태를 기록합니다. 실행마다 사전·코퍼스·모델을 새로 만듭니다. 결과 폴더가 이미 있으면 실행을 거절합니다. `failed`나 `running` 상태가 남으면 로그를 확인하고 새 폴더에서 재시도하세요.
- `results/`에 기존 형식의 CSV·그래프·모델이 생성됩니다. 최종 HTML과 `results/assets/`는 함께 보관하세요. `documents.csv`의 `topic_table_index`를 각 `*_topic_table.csv`의 첫 열과 연결하면 원문 시트와 엑셀 행 번호를 찾을 수 있습니다. 문서 ID는 원본 파일 내용·시트·행을 조합하므로 같은 파일을 그대로 재실행할 때 유지됩니다. `has_tokens=False`인 행은 빈 문서의 위치를 보존하며 토픽 해석과 대표 사례에서 제외하세요.
- `--topics`에 `--date-column date`를 더하면 모델별로 Hot/Cold 시계열 분석을 실행해 `results/lda_k_{토픽수}_rd_{시드}/`에 `time_and_theta.csv`, `hot_and_cold.csv`, `hot_and_cold.png`를 저장합니다. 날짜 열은 원문 시트에 있어야 합니다. 단어가 남지 않은 문서와 날짜를 해석할 수 없는 문서는 회귀분석에서 제외합니다. 날짜와 토픽 비중의 관계는 기간별 표본 구성과 반복 관측의 영향을 받을 수 있습니다.
- 결과 폴더에는 원문 복사본이 남습니다. 빈 문서 보고서와 `run.log`에도 원문 일부가 포함될 수 있으므로 원문과 같은 접근 범위로 보관하세요.

### 에이전트·스크립트에서 사용하기

자동화에는 `run_analysis_local.py`를 사용합니다. 코드를 수정할 필요가 없고, 입력 파일을 바꾸지 않습니다.

1. 종료 코드를 확인합니다. `0`은 성공, `1`은 분석 실패(`run.log` 확인), `2`는 인자 오류나 이미 있는 결과 폴더입니다.
2. `run.json`의 `status`가 `succeeded`인지, `empty_document_count`가 지나치게 크지 않은지 확인합니다.
3. 탐색(`--explore`) 결과는 `results/frequency_analysis.csv`와 `results/lda__explore_topic_number.csv`를 읽습니다.
4. 모델(`--topics`) 결과는 `results/lda_k_{토픽수}_rd_{시드}.csv`(토픽별 단어), `*_topic_table.csv`(문서별 분포), `documents.csv`(원문 행 매핑) 순서로 읽습니다.
5. 토픽 수 선택과 토픽 이름 붙이기는 지표만으로 정하지 말고 대표 문서를 근거로 사용자에게 확인받습니다.

옵션 전체는 `python run_analysis_local.py --help`로 확인합니다.

### 로컬 웹 UI

코드를 수정하지 않고 위 CLI를 브라우저에서 실행할 수 있습니다. 서버는 `127.0.0.1`에서만 열리며 파일을 외부로 보내지 않습니다.

- Windows: `initial_setting.bat` 실행 후 `start.bat`을 실행합니다.
- macOS: 가상환경을 활성화하고 `python app/server.py`를 실행합니다.

화면의 순서대로 XLSX를 올리고, 분석할 열을 고르고, 토픽 수 탐색 결과에서 후보를 눌러 최종 모델을 만듭니다. 올린 XLSX와 불용어 TXT는 `input/`에 복사됩니다. 같은 이름의 파일은 덮어쓰지 않습니다. 분석을 시작하면 `output/<결과 이름>/`에 위 CLI와 같은 결과가 생성됩니다. 분석은 한 번에 하나만 실행하며 로그 확인, 중지, 결과 그래프 보기와 파일 내려받기를 지원합니다. 화면에서 내려받는 CSV는 엑셀에서 한글이 깨지지 않도록 UTF-8 BOM을 붙이며, `output/`의 파일은 그대로입니다. 최종 모델 만들기에서 날짜 열을 고르면 Hot/Cold 시계열 분석도 실행합니다. 종료는 터미널에서 `Ctrl+C`입니다.

## 4. 권장 사용자 워크플로우

1. 원문 엑셀 파일을 준비합니다.
   - `run_analysis.py`의 `_setting()`에서 `xlsx_name`, `raw_sheet_name`, `text_column_name`, `stopwordlist_location`, `preprocessing_min_word_count`를 확인합니다.

2. 전처리를 실행합니다.
   - `tasks`: `[1]`
   - 결과는 같은 엑셀 파일의 `preprocessed_sheet_name` 시트에 저장됩니다. 기본값은 `preprocessed`입니다.
   - 빈 문서는 삭제하지 않고 저장합니다. 대신 로그와 `empty_document_csv_name` 파일에서 빈 문서의 `pandas_index`, 엑셀 행 번호, 원문 미리보기를 확인할 수 있습니다.

3. 빈 문서를 검토하고 입력을 조정합니다.
   - 빈 문서가 생기면 원문 엑셀에서 해당 행을 삭제하거나 원문을 보완합니다.
   - 너무 많은 단어가 제거된 경우 `preprocessing_min_word_count`를 낮춥니다. 이 값은 `n회 이하 등장한 단어를 제거`하는 기준입니다.
   - 불필요한 단어가 남는 경우 사용자 정의 불용어를 추가합니다.
   - 빈 문서가 없어질 때까지 전처리를 반복합니다.

4. 이전 산출물이 새 입력과 섞이지 않도록 정리합니다.
   - 입력 엑셀이나 전처리 기준을 바꾼 뒤 LDA를 다시 돌릴 때는 새 `result_dir`와 `result_model_dir`를 사용하거나, 필요한 결과를 백업한 뒤 기존 결과 폴더를 비웁니다.
   - 같은 결과 폴더에서 새로 만들려면 `reuse_saved_corpus=False`로 둡니다. 이 경우 기존 모델도 재사용하지 않습니다.

5. 필요하면 빈도분석으로 전처리 결과를 점검합니다.
   - `tasks`: `[2]`
   - 결과: `frequency_analysis.csv`, `word_cloud.png`
   - 너무 일반적인 단어가 상위에 남으면 불용어를 보완하고 전처리부터 다시 실행합니다.

6. 적절한 토픽 수 후보를 탐색합니다.
   - `tasks`: `[3]`
   - `topic_number_start`, `topic_number_end`, `topic_number_interval`로 탐색 범위를 정합니다.
   - 불연속 후보만 보고 싶으면 `topic_number_list`에 직접 추가할 수 있습니다. 예: `[5, 7, 10, 12]`
   - 결과: `lda__explore_topic_number.csv`, `lda__perplexity_value.png`, `lda__coherence_value.png`
   - `save_explore_html=True`이면 각 k별 HTML을 저장합니다.
   - `save_explore_topic_detail=True`이면 각 k별 토픽 키워드 CSV와 문서별 토픽 분포 CSV도 저장합니다.

7. 사람이 최종 토픽 수를 선택합니다.
   - `Perplexity` CSV 열에는 Gensim의 `log_perplexity` 반환값인 토큰당 로그 가능도 하한을 저장합니다. 같은 학습 코퍼스에서 하한이 클수록 변환값 `2 ** (-하한)`은 작아집니다. 이 값과 `c_v` coherence는 학습 코퍼스 안에서 후보를 비교할 때 참고합니다. [Gensim API](https://radimrehurek.com/gensim/models/ldamodel.html#gensim.models.ldamodel.LdaModel.log_perplexity).
   - 지표만으로 결정하지 말고 k별 HTML, 토픽 키워드 CSV, 문서별 토픽 분포 CSV를 함께 봅니다.
   - 주요 키워드가 여러 토픽에 과도하게 중복되지 않는지, 특정 주제가 지나치게 쪼개지거나 뭉개지지 않는지, 토픽별 해석이 가능한지를 기준으로 선택합니다.

8. 선택한 토픽 수로 여러 랜덤 바리에이션을 확인합니다.
   - `tasks`: `[4]`
   - `num_topics`에 선택한 토픽 수를 입력합니다.
   - `task_repeat=5`이면 `random_state`를 1씩 증가시키며 같은 토픽 수의 모델 5개를 만듭니다.
   - 결과 파일은 `lda_k_{토픽수}_rd_{랜덤값}` 이름으로 저장됩니다.
   - HTML, 토픽 키워드 CSV, 문서별 토픽 분포 CSV를 비교해 토픽 구조가 크게 흔들리지 않는지 확인합니다.

9. 최종 분석 모델을 선택합니다.
   - 선택한 모델 이름을 기준으로 HTML, 토픽 키워드 CSV, 문서별 토픽 분포 CSV를 해석에 사용합니다.
   - 시계열 분석을 할 경우 `lda_model`에 선택한 모델 경로를 입력하고 `tasks`를 `[5]`로 둡니다.

## 5. 주요 파일과 산출물

| 파일 | 역할 | 주요 산출물 |
| --- | --- | --- |
| `run_analysis.py` | 통합 실행 파일 | 선택한 task 번호에 따라 아래 산출물 생성 |
| `run_analysis_local.py` | 원본을 보존하는 탐색·모델링 CLI | 작업용 XLSX, 실행 기록, 원문 행 매핑, 분석 결과 |
| `app/server.py`, `start.bat` | 위 CLI를 실행하는 로컬 웹 UI | `input/` 업로드, `output/` 결과 |
| `preprocessing.py` | 명사 추출, 불용어 제거, 저빈도 단어 제거 | 엑셀 `preprocessed` 시트, `preprocessing_empty_documents.csv` |
| `frequency_analysis.py` | 전처리 결과의 단어 빈도 확인 | `frequency_analysis.csv`, `word_cloud.png` |
| `lda_explore_topic_number.py` | 토픽 수 후보별 모델 생성과 지표 계산 | `lda__explore_topic_number.csv`, 지표 그래프, k별 HTML/CSV |
| `lda.py` | 선택한 토픽 수로 최종 후보 모델 반복 생성 | 모델 파일, HTML, 토픽 키워드 CSV, 문서별 토픽 분포 CSV |
| `lda_hot_and_cold.py` | 날짜 흐름에 따른 토픽 증감 분석 | `time_and_theta.csv`, `hot_and_cold.csv`, `hot_and_cold.png` |

## 6. 캐시와 재실행 주의사항

`dictionary`, `corpus`, `model/` 파일은 실행 시간을 줄이기 위해 재사용됩니다. 같은 입력과 같은 설정을 반복 실행할 때는 유용하지만, 입력 엑셀이나 전처리 기준이 바뀐 뒤에는 새로 생성해야 합니다.

새 입력으로 다시 분석할 경우 다음 선택지 중 하나를 선택해서 진행해주세요.

1. (추천) 새 `result_dir`, `result_model_dir`를 지정해 기존 결과와 분리합니다.
2. 필요한 결과를 백업한 뒤 기존 결과 폴더를 비우고 다시 실행합니다.
3. 같은 폴더를 계속 사용한다면 `reuse_saved_corpus=False`로 설정합니다. 같은 이름의 산출물은 덮어쓸 수 있습니다.

## 7. 테스트 데이터

샘플로 제공되는 테스트 데이터(`test/input/data.xlsx`)는 AI로 생성한 가상의 B2B SaaS 기업 재직자 1:1 반구조화 면담 응답 140건입니다. 면담 내용은 조직개편, 성과평가, 핵심 인력 이탈 시나리오를 중심으로 구성했으며, 원본 생성 지침과 토픽 사전은 [doc/TEST_DATA_GENERATION_SCENARIO.md](doc/TEST_DATA_GENERATION_SCENARIO.md), 데이터 기술통계는 [doc/TEST_DATA_DESCRIPTIVE_STATISTICS.md](doc/TEST_DATA_DESCRIPTIVE_STATISTICS.md)를 참조합니다.

데이터 생성은 ChatGPT를 통해 2026년 6월 30일에 수행했으며, 한 번에 일괄 생성하지 않고 단계적으로 진행했습니다. 첫째, 시나리오와 토픽 사전을 기준으로 면담일, 부서, 직급, 근속연수, 주 토픽, 보조 토픽, 본문을 가진 응답 초안을 만들었습니다. 둘째, 초안별로 월별 사건과의 정합성, 부서·직급별 관점, 토픽 중심성, 문체 자연성, 응답 간 반복성을 검토했습니다. 셋째, 검토 결과를 바탕으로 긍정·중립·부정 경험, 간접 관찰, 모호한 감정, 덜 정돈된 발화, 회의·메신저·고객 통화·평가 면담 같은 구체적 업무 장면을 보강했습니다. 넷째, 누적된 데이터셋 전체에서 중복·근접 중복, 날짜와 사건 월의 충돌, 메타데이터와 본문의 불일치, 날짜 형식과 보조 토픽 구분자의 일관성을 점검했습니다.

## 8. 설치 확인과 테스트

`requirements.in`에는 직접 사용하는 패키지를, `requirements.txt`에는 하위 패키지까지 고정한 전체 목록을 둡니다. 설치에는 `requirements.txt`를 사용합니다. `requirements.in`을 바꿨다면 [uv](https://docs.astral.sh/uv/)로 다시 생성합니다.

```bash
uv pip compile requirements.in --universal --python-version 3.13 --no-annotate -o requirements.txt
```

설치가 끝나면 스모크 테스트로 분석, 로컬 CLI, 웹 서버의 주요 동작을 확인할 수 있습니다. 가상환경을 활성화한 상태에서 실행합니다. `input/`과 `output/`은 사용하지 않습니다.

```bash
python -m unittest discover -s test -p "smoke*.py" -v
```

이 테스트는 GitHub Actions에서 Windows와 macOS에 대해 PR마다 실행됩니다.
