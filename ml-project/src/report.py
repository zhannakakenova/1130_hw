"""Build charts and the Korean PDF from the current run artifacts."""
from xml.sax.saxutils import escape, quoteattr

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table
from sklearn.metrics import precision_recall_curve

from audit import INSPECTIONS, WEATHER
from teaching_data import SEED, TARGET

INK = "#172B43"
MUTED = "#41556B"
TEAL = "#12655E"
PALETTE = ["#205AA0", "#09786A", "#9E3A5D"]
FONT = "ReportKorean"
CONTENT_WIDTH = 499


def create_charts(records, result, predictions, out, font):
    label_font = FontProperties(fname=font)
    plt.rcParams.update({
        "font.family": label_font.get_name(), "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    })
    plt.rcParams["legend.fontsize"] = 9
    from matplotlib import font_manager
    font_manager.fontManager.addfont(str(font))

    pr = out / "test_pr_curves.png"
    y = predictions[TARGET]
    fig, ax = plt.subplots(figsize=(7.2, 3.35), layout="constrained")
    for (key, model), color in zip(result["models"].items(), PALETTE, strict=True):
        precision, recall, _ = precision_recall_curve(y, predictions[f"{key}_score"])
        ax.step(recall[::-1], precision[::-1], where="pre", color=color, linewidth=1.7,
                label=f'{model["name"]}  (AP {model["test"]["ap"]:.3f})')
    ax.axhline(y.mean(), color=MUTED, linestyle="--", linewidth=1,
               label=f"양성 비율  ({y.mean():.3f})")
    ax.set(xlabel="재현율", ylabel="정밀도", xlim=(0, 1.02), ylim=(0, 1.05),
           title="공통 테스트 구간의 정밀도-재현율 곡선")
    ax.grid(alpha=0.18)
    ax.legend(loc="upper right", frameon=True)
    fig.savefig(pr, dpi=180)
    plt.close(fig)

    timeline = out / "teaching_timeline.png"
    fig, ax = plt.subplots(figsize=(7.2, 2.55), layout="constrained")
    for (split, label), color in zip(
        [("train", "학습"), ("validation", "검증"), ("test", "테스트")], PALETTE, strict=True,
    ):
        dates = result["periods"][split]
        ax.axvspan(pd.Timestamp(dates["first"]), pd.Timestamp(dates["last"]),
                   color=color, alpha=0.13, label=label)
    rate = records.set_index("date")[TARGET].resample("MS").mean()
    ax.plot(rate.index + pd.Timedelta(days=14), rate, color=INK, linewidth=1.45,
            label="월별 양성 비율")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.set(ylabel="양성 비율", xlabel="기록일", ylim=(0, max(0.3, rate.max() + 0.04)))
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="upper left", ncols=4)
    fig.savefig(timeline, dpi=180)
    plt.close(fig)
    return pr, timeline


class Report:
    def __init__(self, path, font, repository):
        pdfmetrics.registerFont(TTFont(FONT, str(font)))
        self.document = SimpleDocTemplate(
            str(path), pagesize=A4, leftMargin=42, rightMargin=42, topMargin=58,
            bottomMargin=53, title="기록 품질 추가 검토 예측", author="Zhanna Kakenova",
        )
        self.story = []
        self.repository = repository

    def paragraph(self, value, size=10.3, leading=16.1, color=INK, markup=False):
        style = ParagraphStyle("ko", fontName=FONT, fontSize=size, leading=leading,
                               textColor=colors.HexColor(color), wordWrap="CJK", alignment=TA_LEFT)
        return Paragraph(value if markup else escape(str(value)), style)

    def text(self, value):
        self.story.extend([self.paragraph(value), Spacer(1, 8)])

    def section(self, name):
        self.story.extend([self.paragraph(name, 22, 30), Spacer(1, 12)])

    def sub(self, name):
        self.story.extend([Spacer(1, 3), self.paragraph(name, 13, 20, TEAL), Spacer(1, 4)])

    def note(self, value):
        self.story.extend([self.paragraph(value, 9, 13.6, MUTED), Spacer(1, 8)])

    def table(self, headers, rows, widths, compact=False):
        size = 8.0 if compact else 9.0
        leading = 10.5 if compact else 12.9
        padding = 2.6 if compact else 5
        cells = [[self.paragraph(str(cell), size, leading, "#FFFFFF" if i == 0 else INK)
                  for cell in row] for i, row in enumerate([headers, *rows])]
        table = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
        table.setStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(TEAL)),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#EEF4F7"), colors.white]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), padding),
            ("BOTTOMPADDING", (0, 0), (-1, -1), padding),
            ("LINEBELOW", (0, -1), (-1, -1), 0.45, colors.HexColor("#B9CBD4")),
        ])
        self.story.extend([table, Spacer(1, 10)])

    def image(self, path, height):
        self.story.extend([Image(str(path), width=CONTENT_WIDTH, height=height), Spacer(1, 5)])

    def page(self):
        self.story.append(PageBreak())

    def footer(self, canvas, document):
        width, height = A4
        canvas.setFont(FONT, 8.2)
        canvas.setFillColor(colors.HexColor(MUTED))
        canvas.drawString(48, height - 34, "기록 품질 추가 검토 예측   /   Zhanna Kakenova")
        canvas.setStrokeColor(colors.HexColor("#CCD9E0"))
        canvas.line(48, 44, width - 48, 44)
        canvas.drawString(48, 29, "GitHub URL 미등록 · 제출 준비 미완료" if not self.repository
                          else "학번 2555042")
        canvas.drawRightString(width - 48, 29, f"{document.page:02d}")

    def build(self):
        self.document.build(self.story, onFirstPage=self.footer, onLaterPages=self.footer)


def purpose(report):
    report.section("기록 품질 추가 검토 예측")
    report.text("Zhanna Kakenova   |   학번 2555042")
    if report.repository:
        url = report.repository
        report.story.extend([report.paragraph(
            f'GitHub 저장소  <link href={quoteattr(url)} color="{TEAL}">{escape(url)}</link>',
            markup=True), Spacer(1, 15)])
    else:
        report.sub("제출 준비 미완료")
        report.text("GitHub 저장소 URL   [실제 저장소 주소 입력]")
    report.section("1) 연구의 목적")
    report.text(
        "입력 시점에 이용 가능한 정보로 추가 검토가 필요한 디지털 기록을 선별하는 이진 분류 실습이다. "
        "양성(1)은 ‘기록 품질 추가 검토 필요’를 뜻한다. 같은 테스트 날짜에서 정형 기준 모형, "
        "과거 요약 통계 모형, 정형·시계열 하이브리드 모형의 순위와 판정 성능을 비교했다."
    )
    report.text(
        "제공된 합성 Excel은 필드의 의미, 자료형, 결측, 중복 및 관측 일자의 연속성 점검에 사용했다. "
        "학습과 평가는 코드에서 독립적으로 생성한 기록과 시스템 시계열로 수행했다. 성능 수치의 적용 범위는 "
        "이 실습에서 정의한 기록 품질 라벨이다."
    )
    report.sub("CRISP-DM 적용")
    report.table(["단계", "수행 내용"], [
        ["업무 이해", "추가 검토 대상의 우선순위 지정 및 세 접근법 비교"],
        ["데이터 이해", "원본 Excel의 시트 구조, 필드 출처 및 날짜 한계 점검"],
        ["데이터 준비", "교육용 생성 데이터, 과거 창 구성, 시간순 분할 및 전처리"],
        ["모델링", "확장형 교차검증으로 후보 설정 비교 및 학습"],
        ["평가", "검증 구간에서 판정 임계값 선택, 공통 테스트 및 오류 분석"],
        ["전개", "VS Code에서 실행 가능한 코드와 재현 절차 제공"],
    ], [100, 399])
    report.note(
        "참고 자료  과제 안내서 PDF 1-2쪽과 timeseries_CV.ipynb. 안내서의 단계별 비교와 평가 지표, "
        "노트북의 과거 시점 이동과 학습 구간 내 5분할 확장형 검증을 적용했다."
    )


def inspections_page(report, a):
    report.page()
    report.section("2) 데이터 수집, 정제 및 분석")
    report.sub("제공 Excel의 검사 시트")
    d = a["date"]
    report.text(
        f'{INSPECTIONS}의 {a["rows"]:,}행 × {a["columns"]}열을 읽었다. '
        f'완전 중복은 {a["duplicate_rows"]}행, lims_data_key 중복은 {a["duplicate_keys"]}건이다. '
        f'mnfctur_de는 {d["first"]} ~ {d["last"]}의 문자열이며 유효 날짜 {d["distinct"]}종, '
        f'파싱 실패 {d["invalid"]}건이다.'
    )
    groups = {
        "식별·출처": ["lims_data_key", "hazard_label", "src_route", "data_source",
                     "expr_iem_nm", "inspct_instt_code"],
        "검사 결과·기준": ["judge_result", "result_value", "result_value_num", "judge_stdr",
                     "judge_stdr_num"],
        "품목·제품·제조사": ["prdlst_code", "train_prdlst_code", "train_prdlst_nm",
                     "train_prdlst_code_2", "train_prdlst_nm_2", "prduct_nm", "mnfctur_cmpny_nm"],
        "날짜·주소·좌표": ["mnfctur_de", "date_basis", "addr", "addr_source",
                     "legal_dong_code", "lat", "lon"],
    }
    rows = []
    for group, fields in groups.items():
        for index, field in enumerate(fields):
            profile = a["fields"][field]
            raw = ", ".join(sorted(profile["excel_types"])) or "전부 빈 셀"
            rows.append([group if index == 0 else "", field, raw, f'{profile["missing"]:,}',
                         f'{profile["distinct"]:,}'])
    report.table(["필드 묶음", "열 이름", "엑셀 셀 유형", "결측", "고유 값"],
                 rows, [105, 164, 91, 66, 73], compact=True)
    report.note(
        "셀 유형 s는 문자열, n은 숫자다. 결측은 pandas 기본 규칙으로 집계했다. "
        "관측된 legal_dong_code는 숫자로 저장된 지역 식별자다. 주소별 위도·경도 유효 범위 위반은 "
        f'{a["coordinates_out_of_range"]}건이며 좌표 쌍은 {a["coordinate_pairs"]:,}개다.'
    )


def weather_page(report, a, weather):
    report.page()
    report.section("2) 데이터 수집, 정제 및 분석")
    report.sub("기준일의 의미와 출처")
    basis = " · ".join(f"{name} {n:,}건" for name, n in a["date_basis"].items())
    report.text(
        f"워크북 date_basis 값은 {basis}이다. 컬럼설명서.csv의 d 및 date_basis 항목은 "
        "mnfctur_de 계열 기준일 값에 date_basis가 출처를 붙인다고 설명한다. 전체테이블정의서.xlsx의 "
        "ba_data 테이블은 원천 mnfctur_de를 ‘제조 일’로 정의한다. 컬럼설명서가 인용한 정의 목록에는 "
        "‘수거일’이 있으나 제공 워크북의 실제 범주는 ‘선적일’을 포함한다. 대체 날짜 선택 우선순위와 "
        "행별 실제 수거일은 제공 자료에서 확인할 수 없었다."
    )
    report.text(
        "워크북의 data_source는 ‘식약처’ 문자열이다. 제품·기관·주소·좌표의 실제 원천 레코드나 생성 방식은 "
        "확인되지 않았다. addr_source에는 제조사 소재지, 업소 주소, 인허가대장, 해외제조업소, "
        "제조사 소재지(보완)가 있어 좌표를 채취 장소로 확정할 수 없다."
    )
    report.sub("제공 Excel의 일별 기상 시트")
    d = weather["date"]
    slots = weather["calendar_days"] * len(weather["sites"])
    report.text(
        f'{WEATHER}는 {weather["rows"]:,}행 × {weather["columns"]}열이다. '
        f'weather_date 문자열은 {d["first"]} ~ {d["last"]}의 {d["distinct"]}일이며 '
        f'파싱 실패는 {d["invalid"]}건이다. 전체 행 중복 {weather["duplicate_rows"]}건, '
        f'날짜·좌표 키 중복 {weather["duplicate_day_coordinate_keys"]}건, '
        f'위경도 범위 위반 {weather["coordinates_out_of_range"]}건이다.'
    )
    report.table(["위도", "경도", "관측일", "누락일", "첫 누락일"], [
        [f'{s["lat"]:.6f}', f'{s["lon"]:.6f}', s["days"], s["missing_calendar"],
         s["first_missing"]] for s in weather["sites"]
    ], [94, 94, 76, 76, 159])
    report.text(
        f'전체 달력에서 모든 좌표가 동시에 비는 날은 {weather["dates_missing_everywhere"]}일이다. '
        f'좌표별 달력으로 확인하면 {slots:,}개 날짜·좌표 조합 가운데 {slots-weather["rows"]:,}개가 '
        f'빠져 있다(관측률 {weather["rows"]/slots:.1%}). 관측된 행의 여섯 열은 셀 결측이 0건이다. '
        "위경도와 avg_temp, avg_humidity, avg_solar_rad는 숫자다."
    )
    report.note(
        "기상 필드는 평균기온·평균습도·평균일사량을 나타내는 열 이름이다. 워크북에는 관측소 ID, "
        "단위, 실제 관측 출처를 확인할 메타데이터가 없다. 원본 날짜·좌표는 품질 점검에서만 사용했다."
    )


def features_page(report, records, timeline):
    report.page()
    report.section("3) 특성 공학")
    report.sub("교육용 기록과 시스템 로그 생성")
    report.text(
        f"난수 시드 {SEED}로 하루 한 건씩 {len(records):,}개 기록과 1,360일의 일별 로그를 생성했다. "
        "각 로그는 자기회귀 잡음과 주기 성분을 가진 대기 부하, 형식 변동, 피드 변동 지수다. "
        "첫 100일은 과거 창을 구성하는 데 사용했다. Excel의 값과 날짜는 생성기에 전달하지 않았다."
    )
    report.text(
        "기록별 필드 수, 제출 지연, 재시도 수, 입력 방식, 스키마 버전과 과거 로그를 사용해 로짓을 만들었다. "
        "로짓에 영향을 주는 과거 항은 직전 7일 대기 부하 평균, 최근 5일과 그 이전 5일의 형식 평균 차이, "
        "직전 30일 피드 표준편차다. 확률에서 베르누이 라벨을 추출한 뒤 입력에 결측을 주입했다. "
        "후반부에 양성 확률을 소폭 이동시키고 새 스키마 v3을 추가했다."
    )
    report.image(timeline, 177)
    report.note(
        f'그림 1. 교육용 기록의 월별 양성 비율과 시간순 분할. 전체 양성 비율은 {records[TARGET].mean():.1%}다. '
        "경계가 있는 달의 비율은 그 달의 기록을 함께 집계한 시각화 값이다."
    )
    report.sub("과거 창과 전처리")
    report.text(
        "기록일 t마다 t-7, t-14, t-30, t-60, t-100일부터 t-1일까지 다섯 창을 구성했다. "
        "요약 모형은 세 로그에 대해 평균·모표준편차·최솟값·최댓값을 계산해 60개 변수를 추가했다. "
        "하이브리드는 100일의 일별 로그를 GRU에 넣고 마지막 상태와 다섯 길이의 은닉 상태 평균을 결합했다."
    )
    report.text(
        "모든 창의 실제 시작일, 종료일과 t 미만 여부를 검사했다. 학습·검증·테스트 경계의 여섯 기준일에서 "
        "당일 및 이후 로그를 큰 값으로 치환한 뒤 시계열 창과 요약 특성이 동일함을 확인했다. "
        "평가는 순차적으로 이미 관측된 과거 로그를 사용할 수 있는 상황을 가정한다."
    )
    report.text(
        "폴드마다 학습 구간의 중앙값, 결측 지시자, 원-핫 범주와 표준화 통계를 새로 적합했다. "
        "시계열 전처리는 해당 학습 창을 펼친 일별 행에만 적합했다. 새 범주는 원-핫 인코더가 "
        "0 벡터로 처리한다. 평가 구간에는 학습한 변환을 적용했다."
    )


def dates_text(period):
    return f'{period["first"]} ~ {period["last"]}'


def selection_page(report, result):
    report.page()
    report.section("4) 예측 모형 선택 및 평가")
    report.sub("시간순 분할과 후보 선택")
    report.table(["구간", "기록일", "건수", "양성", "양성 비율"], [
        [label, dates_text(p), p["n"], p["positives"], f'{p["positives"]/p["n"]:.1%}']
        for label, p in zip(["학습", "검증", "테스트"], result["periods"].values(), strict=True)
    ], [79, 201, 65, 68, 86])
    report.text(
        "수업 노트북과 같이 학습 구간에서만 TimeSeriesSplit(n_splits=5)을 사용했다. "
        "학습 시작점은 고정하고 종료점을 확장했다. 각 폴드의 다음 140일을 검증에 사용했다. "
        "학습 또는 내부 검증에 단일 클래스만 있으면 해당 폴드 AP를 집계에서 제외한다."
    )
    report.table(["폴드", "학습 구간 · 건수/양성", "내부 검증 구간 · 건수/양성", "상태"], [
        [f["fold"], f'{dates_text(f["train"])} · {f["train"]["n"]}/{f["train"]["positives"]}',
         f'{dates_text(f["validation"])} · {f["validation"]["n"]}/{f["validation"]["positives"]}',
         f["status"]] for f in result["folds"]
    ], [42, 187, 194, 76])
    skipped = sum(fold["status"] != "정상" for fold in result["folds"])
    report.note(f"이번 실행에서 단일 클래스가 포함되어 AP 집계에서 제외된 폴드는 {skipped}개다.")
    report.text(
        "정형 기준과 요약 통계 모형은 균형 클래스 가중치를 적용한 로지스틱 회귀다. "
        "하이브리드는 12차원 정형 Dense 분기와 GRU 분기, 결합 Dense 계층으로 구성했다. "
        "가중 이진 교차 엔트로피와 AdamW를 사용해 CPU에서 18회 반복 학습했다."
    )
    rows = []
    for model in result["models"].values():
        for candidate in model["search"]:
            p = candidate["parameter"]
            fold_scores = [f"{value:.3f}" if value is not None else "제외"
                           for value in candidate["fold_ap"]]
            mean = candidate["mean_ap"]
            rows.append([model["name"], str(p) + (" 선택" if p == model["parameter"] else ""),
                         *fold_scores, f"{mean:.3f}" if mean is not None else "제외"])
    report.table(["모형", "후보", "1", "2", "3", "4", "5", "평균 AP"],
                 rows, [143, 65, 47, 47, 47, 47, 47, 56], compact=True)
    report.note("회귀 후보는 역정규화 강도 C, 하이브리드 후보는 GRU 은닉 차원이다. 평균 AP 최대 후보를 선택했다.")
    report.text(
        "선택한 모형은 전체 학습 구간으로 다시 적합했다. 별도 검증 구간에서 F1 최대 임계값을 선택했고 "
        "동률이면 큰 임계값을 사용했다. 그 뒤 공통 테스트 구간의 지표를 계산했다."
    )


def test_page(report, result, pr):
    report.page()
    report.section("4) 예측 모형 선택 및 평가")
    report.sub("공통 테스트 구간의 성능")
    rows = []
    matrices = []
    for model in result["models"].values():
        score = model["test"]
        rows.append([model["name"], f'{model["threshold"]:.3f}', f'{score["ap"]:.3f}',
                     f'{score["recall"]:.3f}', f'{score["f1"]:.3f}', f'{score["roc_auc"]:.3f}'])
        matrices.append([model["name"], score["tn"], score["fp"], score["fn"], score["tp"]])
    report.table(["모형", "임계값", "AP", "재현율", "F1", "ROC-AUC"],
                 rows, [155, 68, 60, 70, 61, 85])
    report.table(["혼동행렬", "진음성 TN", "위양성 FP", "위음성 FN", "진양성 TP"],
                 matrices, [155, 86, 86, 86, 86])
    report.note(
        "혼동행렬의 행은 실제 0, 1이고 열은 예측 0, 1이다. 각 행렬은 [[TN, FP], [FN, TP]]로 읽는다. "
        "임계값과 지표는 표에서 소수 셋째 자리로 표시했다."
    )
    report.image(pr, 232)
    report.note("그림 2. 공통 테스트의 정밀도-재현율 곡선. PR-AUC 지표로 Average Precision(AP)을 사용했다.")
    baseline = result["models"]["baseline"]["test"]
    aggregate = result["models"]["aggregates"]["test"]
    hybrid = result["models"]["hybrid"]["test"]
    highest = max(result["models"].values(), key=lambda model: model["test"]["ap"])
    change = aggregate["ap"] - baseline["ap"]
    validation_recall = result["models"]["hybrid"]["validation"]["recall"]
    report.text(
        f'가장 높은 테스트 AP는 {highest["name"]}의 {highest["test"]["ap"]:.3f}이다. '
        f'요약 통계를 추가했을 때 정형 기준 대비 AP 변화는 {change:+.3f}이다. '
        f'검증에서 정한 임계값을 그대로 적용했을 때 하이브리드 재현율은 검증 {validation_recall:.3f}, '
        f'테스트 {hybrid["recall"]:.3f}이었다. 같은 테스트에서 정형 기준 모형의 재현율은 '
        f'{baseline["recall"]:.3f}이었다.'
    )


def error_page(report, result, predictions):
    report.page()
    report.section("4) 예측 모형 선택 및 평가")
    report.sub("위양성·위음성 사례")
    rows = []
    for key, model in result["models"].items():
        binary = predictions[f"{key}_prediction"]
        score = f"{key}_score"
        fp = predictions[(predictions[TARGET] == 0) & (binary == 1)]
        fn = predictions[(predictions[TARGET] == 1) & (binary == 0)]
        for label, errors, ascending in [("위양성", fp, False), ("위음성", fn, True)]:
            if errors.empty:
                rows.append([model["name"], label, "사례 없음", "-", "-", "-", "-"])
                continue
            row = errors.sort_values(score, ascending=ascending).iloc[0]
            mode = {"batch": "일괄", "form": "양식", "manual": "수동"}.get(row.entry_mode, "결측")
            rows.append([model["name"], label, row.record_id, row.date.date().isoformat(),
                         mode, row.schema_version, f"{row[score]:.3f}"])
    report.table(["모형", "오류", "기록 ID", "기록일", "입력", "버전", "점수"],
                 rows, [130, 51, 61, 86, 55, 52, 64])
    report.note("모형별 최고 점수 위양성과 최저 점수 위음성을 한 건씩 제시했다. 전체 판정은 test_predictions.csv에 수록했다.")

    key = "hybrid"
    score = predictions[f"{key}_score"]
    threshold = result["models"][key]["threshold"]
    fp = (predictions[TARGET] == 0) & (score >= threshold)
    fn = (predictions[TARGET] == 1) & (score < threshold)
    if fp.any() and fn.any():
        examples = []
        for label, index in [("위양성", score[fp].idxmax()), ("위음성", score[fn].idxmin())]:
            row = predictions.loc[index]
            count = "결측" if pd.isna(row.field_count) else f"{row.field_count:.0f}개"
            delay = "결측" if pd.isna(row.submission_delay) else f"{row.submission_delay:.2f}"
            examples.append(f"{label} {row.record_id}는 필드 {count}, 제출 지연 {delay}, "
                            f"재시도 {row.retry_count:.0f}회")
        report.text(f"하이브리드의 대표 {examples[0]}였다. {examples[1]}였다. "
                    "이 값은 입력 기록의 특징을 보여 주며 변수별 영향력은 측정하지 않았다.")
    rows = []
    for version, group in predictions.groupby("schema_version"):
        n1 = int(group[TARGET].sum())
        n0 = len(group) - n1
        nfp, nfn = int(fp.loc[group.index].sum()), int(fn.loc[group.index].sum())
        rows.append([version, n0, f"{nfp}/{n0}" if n0 else "산정 불가", n1,
                     f"{nfn}/{n1}" if n1 else "산정 불가"])
    report.table(["스키마", "실제 음성", "위양성/음성", "실제 양성", "위음성/양성"],
                 rows, [107, 95, 100, 95, 102])
    report.text(
        f"하이브리드의 검증 임계값은 {threshold:.3f}이다. 표는 테스트에서 버전별 위양성과 위음성의 "
        "분모를 함께 제시한다. 후반의 v3 범주는 학습에 없었고 생성 규칙에도 후반 확률 변화가 있다. "
        "기간과 버전 효과가 함께 변해 오류 원인을 개별 변수에 귀속하기 어렵다. 라벨의 확률적 추출도 "
        "높은 점수 음성과 낮은 점수 양성을 만들 수 있다."
    )
    report.sub("한계와 발표 구성")
    report.text(
        "결과는 한 난수 시드와 한 시간 분할에서 얻은 값이다. 실제 식품 검사와 기상 관측 사이의 "
        "관계나 운영 성능에 대한 검증은 수행 범위 밖이다. 클래스 가중치를 사용한 점수의 확률 보정도 검증 범위에 포함하지 않았다."
    )
    report.text(
        "발표 5장 구성  ① 목표와 양성 라벨  ② 원본 Excel 품질과 교육 데이터 생성  "
        "③ 시간순 분할과 미래 로그 차단  ④ AP·재현율·혼동행렬 비교  ⑤ 오류 사례와 적용 범위"
    )


def create_report(audit, records, result, predictions, out, font, repository):
    if not font.is_file():
        raise FileNotFoundError(f"Korean TrueType font not found: {font}. Use --font.")
    pr, timeline = create_charts(records, result, predictions, out, font)
    pdf_dir = out / "pdf"
    pdf_dir.mkdir(exist_ok=True)
    path = pdf_dir / "2555042_Zhanna_Kakenova.pdf"
    report = Report(path, font, repository)
    purpose(report)
    inspections_page(report, audit[INSPECTIONS])
    weather_page(report, audit[INSPECTIONS], audit[WEATHER])
    features_page(report, records, timeline)
    selection_page(report, result)
    test_page(report, result, pr)
    error_page(report, result, predictions)
    report.build()
    return path
