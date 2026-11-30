# 기록 품질 추가 검토 예측

**Zhanna Kakenova · 학번 2555042**

두 Excel 시트의 구조와 날짜·좌표·결측을 점검하고, 별도 생성한 디지털 기록 데이터로 시간순 분류 모델을 비교한다. 교육용 양성 라벨 `needs_review=1`은 ‘기록 품질 추가 검토 필요’를 뜻한다.

## VS Code와 macOS에서 실행

Apple Silicon Mac의 CPython 3.13에서 검증했다. VS Code에서 이 폴더를 열고 터미널에서 실행한다.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/run.py
```

VS Code에서 **Python: Select Interpreter**를 실행해 `.venv/bin/python`을 선택한다. 기본 한글 글꼴은 `/Library/Fonts/Arial Unicode.ttf`다. 이 파일이 없으면 설치된 한글 TrueType 글꼴을 지정한다.

```bash
python src/run.py --font '/path/to/KoreanFont.ttf'
```

`references/`에는 제공받은 Excel, 수업 노트북, 과제 안내서가 있다. 별도 경로의 Excel을 읽으려면 `--workbook`을 사용한다. 출력 경로는 `--output`으로 바꿀 수 있다. 원본 Excel은 읽기 전용으로 사용한다.

## GitHub 주소

PDF는 GitHub의 `origin` 주소를 인식한다. 실제 저장소가 있으면 `--github-url`과 실제 HTTPS 주소로 다시 실행할 수 있다. 주소가 없는 PDF에는 첫 페이지의 입력란과 각 페이지의 ‘제출 준비 미완료’ 상태가 표시된다.

## 결과 파일

| 파일 | 내용 |
|---|---|
| `output/pdf/2555042_Zhanna_Kakenova.pdf` | 한국어 보고서, 그래프 및 발표 구성 |
| `output/workbook_audit.json` | 원본 Excel 자료형·결측·중복과 날짜·좌표별 완전성 |
| `output/teaching_records.csv` | 별도 생성한 정형 기록과 정답 |
| `output/teaching_history.csv` | 결측이 포함된 일별 시스템 로그 |
| `output/experiment.json` | 분할 날짜와 양성 수, 폴드별 후보 AP, 임계값 및 평가 지표 |
| `output/test_predictions.csv` | 공통 테스트의 실제 라벨, 모형별 점수와 이진 판정 |
| `output/teaching_timeline.png`, `output/test_pr_curves.png` | 한국어 그래프 |

## 평가 절차

- 생성 시드는 `2555042`다. 날짜는 하루 단위로 증가한다. 시스템 로그는 첫 100일의 이력을 제공한다.
- 학습 840건, 검증 180건, 테스트 240건을 시간순으로 고정한다. 학습 구간 안의 확장형 5폴드 평균 AP로 후보를 비교한다. 단일 클래스 폴드는 상태를 기록하고 AP 평균에서 제외한다.
- 7/14/30/60/100일 창은 기준일 직전일에 끝난다. 실행 시 모든 창의 날짜를 검사하고, 분할 경계에서 당일·미래 로그를 바꿔도 창과 요약 특성이 동일한지 검증한다.
- 폴드마다 학습 구간에서만 결측 대체·범주 인코딩·표준화와 모델을 적합한다. 별도 검증 구간의 최대 F1로 임계값을 정하고 공통 테스트에서 평가한다.
- 원본 날짜 해석에는 워크북의 `date_basis`, 과제 안내서, 다운로드 폴더의 보조 자료 `컬럼설명서.csv` (`d`, `date_basis`) 및 `전체테이블정의서.xlsx` (`ba_data 테이블`의 `mnfctur_de`)를 참고했다. 보조 자료는 원본 감사 코드의 실행 입력에 포함되지 않는다.
