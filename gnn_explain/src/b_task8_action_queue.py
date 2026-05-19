"""
TASK: TASK-8
INPUT: data/campaign_clusters.pkl, data/predictions.pkl
OUTPUT: data/action_queue.pkl, Dash 탭 레이아웃 + 콜백
EXPLAINER_DEPENDENT: True  ← 클러스터 위험도 재계산 시 큐 순서 변경
포지셔닝: 담당자가 "오늘 조치할 클러스터"를 우선순위대로 처리하는 워크플로우
"""

import os
import pickle, json
from datetime import datetime
from dash import html, dcc, Input, Output, State, ctx

_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
QUEUE_STATE_PATH = os.path.join(_DATA_DIR, "action_queue_state.json")


def load_queue_state():
    """담당자 조치 상태 영속 저장 (대시보드 재시작해도 유지)"""
    try:
        with open(QUEUE_STATE_PATH) as f:
            return json.load(f)
    except FileNotFoundError:
        return {}

def save_queue_state(state: dict):
    with open(QUEUE_STATE_PATH, "w") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def build_action_queue_layout():
    with open(os.path.join(_DATA_DIR, "campaign_clusters.pkl"), "rb") as f:
        clusters = pickle.load(f)

    queue_state = load_queue_state()

    rows = []
    for c in clusters[:20]:  # 상위 20개
        cid     = c["cluster_id"]
        status  = queue_state.get(cid, {}).get("status", "미검토")
        note    = queue_state.get(cid, {}).get("note", "")

        status_color = {
            "미검토":    ("#F1EFE8", "#5F5E5A"),
            "검토 중":   ("#FAEEDA", "#854F0B"),
            "조치 완료": ("#E1F5EE", "#0F6E56"),
            "정상 확인": ("#E6F1FB", "#185FA5"),
        }.get(status, ("#F1EFE8", "#5F5E5A"))

        rows.append(html.Div([
            # 클러스터 정보 행
            html.Div([
                html.Div([
                    html.Span(cid, style={"fontWeight":"500","fontSize":"14px",
                                          "marginRight":"10px"}),
                    html.Span(f"위험도 {c['risk_score']:.3f}",
                              style={"background":"#FAECE7","color":"#993C1D",
                                     "padding":"2px 7px","borderRadius":"4px",
                                     "fontSize":"12px","marginRight":"8px"}),
                    html.Span(f"리뷰 {c['size']}건",
                              style={"fontSize":"12px","color":"#888",
                                     "marginRight":"8px"}),
                    html.Span(f"식당 {len(c['prod_ids'])}곳",
                              style={"fontSize":"12px","color":"#888",
                                     "marginRight":"8px"}),
                    html.Span(f"사기 예측 {c['fraud_pred_ratio']*100:.0f}%",
                              style={"fontSize":"12px","color":"#888"}),
                ]),
                html.Div([
                    html.Span(status,
                              style={"background":status_color[0],
                                     "color":status_color[1],
                                     "padding":"3px 10px","borderRadius":"4px",
                                     "fontSize":"12px","marginRight":"8px"}),
                    dcc.Dropdown(
                        id={"type":"queue-status","index":cid},
                        options=[{"label":s,"value":s}
                                 for s in ["미검토","검토 중","조치 완료","정상 확인"]],
                        value=status,
                        clearable=False,
                        style={"width":"130px","fontSize":"12px","display":"inline-block"},
                    ),
                ]),
            ], style={"display":"flex","justifyContent":"space-between",
                      "alignItems":"center","marginBottom":"6px"}),

            # 메모
            dcc.Textarea(
                id={"type":"queue-note","index":cid},
                value=note,
                placeholder="담당자 메모...",
                style={"width":"100%","height":"40px","fontSize":"12px",
                       "border":"1px solid #E0E0E0","borderRadius":"6px",
                       "padding":"6px","resize":"none","color":"#444"},
            ),

        ], style={
            "padding":"14px 16px","marginBottom":"10px",
            "background":"white","borderRadius":"10px",
            "border":"1.5px solid " + ("#E24B4A" if c["risk_score"]>0.3
                                        else "#E0E0E0"),
            "boxShadow":"0 1px 4px rgba(0,0,0,0.06)",
        }, id=f"queue-row-{cid}"))

    return html.Div([
        html.Div([
            html.Div("조치 큐 — 오늘 검토할 캠페인 클러스터",
                     style={"fontSize":"16px","fontWeight":"500"}),
            html.Div(f"총 {len(clusters)}개 클러스터 | "
                     f"위험도 순 정렬 | 상위 20개 표시",
                     style={"fontSize":"12px","color":"#888","marginTop":"2px"}),
        ], style={"marginBottom":"16px"}),

        html.Div(rows),

        html.Div(id="queue-save-status",
                 style={"fontSize":"12px","color":"#1D9E75","marginTop":"8px"}),
    ], style={"padding":"16px"})


def register_queue_callbacks(app):
    from dash import ALL

    @app.callback(
        Output("queue-save-status", "children"),
        Input({"type":"queue-status","index":ALL}, "value"),
        Input({"type":"queue-note",  "index":ALL}, "value"),
        State({"type":"queue-status","index":ALL}, "id"),
        prevent_initial_call=True,
    )
    def save_queue(statuses, notes, ids):
        state = load_queue_state()
        for id_obj, status, note in zip(ids, statuses, notes):
            cid = id_obj["index"]
            state[cid] = {
                "status":     status,
                "note":       note,
                "updated_at": datetime.now().isoformat(),
            }
        save_queue_state(state)
        return f"✓ 저장 완료 ({datetime.now().strftime('%H:%M:%S')})"


if __name__ == "__main__":
    print("=" * 50)
    print("TASK-8 — 조치 큐 검증")
    print("=" * 50)

    # 레이아웃 생성
    layout = build_action_queue_layout()
    print(f"\n[레이아웃] type={type(layout).__name__} ✅")

    # 큐 상태 저장/로드 테스트
    test_state = {"CLU-001": {"status": "검토 중", "note": "테스트",
                               "updated_at": datetime.now().isoformat()}}
    save_queue_state(test_state)
    loaded = load_queue_state()
    assert loaded["CLU-001"]["status"] == "검토 중", "상태 저장/로드 실패"
    print(f"[상태 저장/로드] {QUEUE_STATE_PATH} ✅")

    # 콜백 등록
    from dash import Dash
    app = Dash(__name__)
    register_queue_callbacks(app)
    print(f"[콜백] {len(app.callback_map)}개 콜백 등록 ✅")

    # 테스트용 더미 상태 초기화
    save_queue_state({})
    print("\n✅ TASK-8 완료 — C 트랙 import 준비됨")
