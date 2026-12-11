# AI 작업 지침

이 저장소는 공개된 프로젝트이므로 기존 사용자의 코드와 결과 재사용을 깨지 않는 것을 우선한다.

## 유지보수 단계

- 이 저장소는 안정(stable) 유지보수 단계다. 버그, 보안, 실행환경 호환성 문제만 고치고, 새 기능은 사용자가 명시적으로 요청할 때만 추가한다.

## 작업 시작

- 먼저 `git status --short`와 관련 문서·코드를 확인한다.
- 기존 변경과 겹치면 내용을 보존하고, 충돌 가능성이 있으면 수정 전에 사용자에게 확인한다. 관련 없는 파일은 함께 수정하지 않는다.
- `input/`과 `output/`은 사용자 데이터 영역이다. 명시적 요청 없이 삭제하거나 덮어쓰지 않고, 검증에는 `test/input/`과 `test/output/`을 우선 사용한다.

## 호환성

- 기존 공개 진입점은 유지한다. 여기에는 파일명, 함수명, 설정 함수명, 인자, 반환값, 실행 방식이 포함된다.
- 결과 파일의 이름, 저장 위치, CSV 컬럼명처럼 사용자가 후처리에 의존할 수 있는 출력 형식도 유지한다.
- 위 호환성을 깨야만 버그를 고칠 수 있거나 기능을 추가할 수 있다면 구현 전에 사용자 승인을 받는다.

## 변경 방식

- 기존 구조와 흐름을 최대한 유지하면서 필요한 부분만 작게 수정한다.
- 새 파일, 새 함수, 새 클래스, 새 의존성은 기존 코드 안에서 해결하기 어렵거나 중복을 분명히 줄일 때만 추가한다.
- 기능과 직접 관련 없는 포맷 변경, 파일 이동, 스타일 정리는 피한다.

## 파일 형식

- 코드와 문서는 LF 줄 끝을 사용한다. CRLF로 저장하거나 기존 파일의 줄 끝을 불필요하게 바꾸지 않는다.
- 파일 수정 후에는 가능한 경우 `git diff --check`로 whitespace error와 CRLF 관련 문제를 확인한다.
- 인코딩은 기존 파일과 동일하게 유지하고, 특별한 이유가 없으면 UTF-8 텍스트로 저장한다.

## 실행 환경

- 파이썬 실행과 검증은 Windows에서 `.venv\Scripts\python.exe`, macOS·Linux에서 `.venv/bin/python`을 사용한다.
- 시스템 `python`, `python3`, Codex 번들 런타임은 `.venv`를 사용할 수 없을 때만 쓰고, 그 이유를 완료 보고에 적는다.

## 문서

- `README.md`를 현재 구현된 공개 기능과 사용법의 기준 문서로 유지한다.
- `doc/TEST_DATA_*.md`는 샘플 데이터의 생성 근거와 세부 정보다.
- AI 작업 원칙과 유지보수 규칙은 이 파일에만 적는다.
- 같은 내용을 여러 문서에 반복하지 않고 기준 문서로 연결한다.

## 로컬 웹 UI와 실행환경

- 웹 UI(`app/`)는 `run_analysis_local.py`를 실행하는 보조 진입점이다. 서버는 `127.0.0.1`에만 바인딩하고 파일을 외부로 보내지 않으며, 외부 CDN 자산을 쓰지 않는다.
- `initial_setting.bat`과 `start.bat`은 관리자 권한, 전역 PATH, 시스템 Python을 건드리지 않고 프로젝트 폴더 안에서 동작한다.

## 검증

- 별도 지시가 없으면 변경 범위에 맞춘 최소 검증만 수행한다.
- 스모크 테스트는 `.venv/bin/python -m unittest discover -s test -p "smoke*.py"`(Windows는 `.venv\Scripts\python.exe`)로 실행한다. 의존성을 올렸을 때는 `test/input/`의 샘플로 `run_analysis.py` 전체 작업(1~5)을 임시 폴더에서 실행해 확인한다.
- Python은 `gensim`의 설치 파일이 지원하는 3.13을 쓴다. `gensim`이 3.14 이상을 지원하면 `.python-version`, README의 설치 안내와 `requirements.txt` 생성 명령의 버전을 함께 올린다(CI는 `.python-version`을 읽는다).
- 일반 변경은 로컬에서 검증한다. 설치·호환성을 두 OS에서 다시 확인해야 하는 경우에만 GitHub Actions의 `CI`를 수동 실행한다.
- 위 의존성 확인 외의 긴 전체 파이프라인 실행은 사용자가 직접 확인할 수 있도록 남기고, AI는 문법 확인이나 좁은 범위의 스모크 테스트를 우선한다.
- 실행하지 못했거나 확인하지 못한 부분은 완료 보고에 적는다.

## 주석

- 사용자가 실수하기 쉬운 설정값, 입력 데이터 형식, 결과 해석, 예외 처리에는 짧은 주석을 둔다.
- 코드만 봐도 알 수 있는 설명형 주석은 추가하지 않는다.
- 기존 주석의 언어와 톤을 따른다.

<!-- ysm-baseline:start rev=3062316474 -->
## 공통 작업 규칙

이 구역은 [`ysm-skills` 프로젝트 적용 표준](https://github.com/yimsemin/ysm-skills/blob/main/baseline/project-standard.md)에 따라 갱신한다. 프로젝트 고유 규칙과 채택한 [조건부 기준](https://github.com/yimsemin/ysm-skills/blob/main/baseline/conditional-rules.md)은 관리 구역 밖에 둔다.

- Git 훅은 `core.hooksPath=.githooks`로 활성화한다. 커밋 메시지와 PR 제목·본문에는 기여자와 봇 모두 AI 표식·트레일러를 넣지 않는다.
- 저장소 내부 작업 브랜치는 `feat/`, `fix/`, `docs/`, `chore/`, `ci/` 뒤에 kebab-case를 권장한다. 커밋·PR 제목은 `<type>(<선택 scope>): <요약>` 형식을 따른다.
- `main`과 `develop`은 PR로 갱신한다. `main`의 첫 커밋과 쓰기 권한자가 한 명인 저장소의 직행 선언은 예외다. 보호 브랜치와 태그의 강제 변경은 팀의 승인과 [표준에 명시된 보호 절차](https://github.com/yimsemin/ysm-skills/blob/main/baseline/project-standard.md#git-예외와-프로젝트별-설정)를 따른다.
- Dependabot이 지원하는 의존성 또는 외부 GitHub Actions를 실제로 사용하는 활성 저장소에는 Dependabot을 설정한다. Dependabot PR은 유지관리자가 검토 후 승인해 병합하고 작업 브랜치를 정리한다. 자동 병합은 금지한다.
- 프로젝트 전용 의존성, 가상환경, 캐시와 생성물을 프로젝트 폴더에 둔다. 폴더를 삭제하면 프로젝트 전용 설치물과 파일도 함께 삭제되는 구성을 유지한다.
- 비밀값과 개인·운영 데이터는 Git에 넣지 않는다. GitHub Actions는 기본 읽기 권한을 쓰고 필요한 작업에만 쓰기 권한을 준다. 포크 PR에 시크릿을 노출하지 않는다.
<!-- ysm-baseline:end -->
