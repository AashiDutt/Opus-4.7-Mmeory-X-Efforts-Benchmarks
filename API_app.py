"""
Opus 4.7 Memory × Effort Benchmark Harness
2D matrix: 3 effort levels × memory on/off × 3 tasks
Claude Opus via OpenRouter (OpenAI-compatible API)
"""

import streamlit as st
from openai import APIError, OpenAI
import os
import time
import json
from datetime import datetime
from dataclasses import dataclass, asdict
import pandas as pd
import plotly.graph_objects as go

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Opus 4.7 · Memory × Effort Benchmark",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&family=IBM+Plex+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
code, pre, .stCode { font-family: 'JetBrains Mono', monospace !important; }

.hero {
    border: 0.5px solid var(--color-border-tertiary);
    border-radius: 14px; padding: 24px 28px; margin-bottom: 20px;
}
.hero-eyebrow {
    font-size: 11px; font-weight: 500; letter-spacing: 0.08em;
    text-transform: uppercase; color: var(--color-text-secondary);
    margin-bottom: 8px; font-family: 'JetBrains Mono', monospace;
}
.hero-title { font-size: 22px; font-weight: 500; margin: 0 0 6px; color: var(--color-text-primary); }
.hero-sub { font-size: 14px; color: var(--color-text-secondary); margin: 0; line-height: 1.6; }

.phase-header {
    font-size: 11px; font-weight: 500; letter-spacing: 0.08em;
    text-transform: uppercase; color: var(--color-text-secondary);
    font-family: 'JetBrains Mono', monospace; margin: 28px 0 12px;
}

.task-card {
    border: 0.5px solid var(--color-border-tertiary);
    border-radius: 10px; padding: 14px 16px; margin-bottom: 8px;
}
.task-num {
    font-size: 11px; font-weight: 500; color: var(--color-text-tertiary);
    font-family: 'JetBrains Mono', monospace; margin-bottom: 4px;
}
.task-name { font-size: 14px; font-weight: 500; margin: 0 0 2px; color: var(--color-text-primary); }
.task-cat  { font-size: 12px; color: var(--color-text-secondary); }

.memory-box {
    border: 0.5px solid var(--color-border-warning);
    border-radius: 8px; padding: 12px 14px;
    background: var(--color-background-warning);
    font-size: 12px; line-height: 1.7;
    font-family: 'JetBrains Mono', monospace;
    white-space: pre-wrap; color: var(--color-text-warning);
}
.memory-label {
    font-size: 11px; font-weight: 500; letter-spacing: 0.06em;
    text-transform: uppercase; color: var(--color-text-warning);
    margin-bottom: 6px; font-family: 'JetBrains Mono', monospace;
}

.effort-pill {
    display: inline-block; font-size: 11px; font-weight: 500;
    padding: 2px 9px; border-radius: 99px;
    font-family: 'JetBrains Mono', monospace;
}
.effort-high  { background: var(--color-background-secondary); color: var(--color-text-secondary); border: 0.5px solid var(--color-border-secondary); }
.effort-xhigh { background: var(--color-background-info); color: var(--color-text-info); border: 0.5px solid var(--color-border-info); }
.effort-max   { background: var(--color-background-warning); color: var(--color-text-warning); border: 0.5px solid var(--color-border-warning); }

.run-badge {
    display: inline-block; font-size: 11px; font-weight: 500;
    padding: 2px 9px; border-radius: 99px;
    font-family: 'JetBrains Mono', monospace;
}
.run-mem   { background: var(--color-background-warning); color: var(--color-text-warning); border: 0.5px solid var(--color-border-warning); }
.run-nomem { background: var(--color-background-secondary); color: var(--color-text-secondary); border: 0.5px solid var(--color-border-secondary); }

.score-pill {
    display: inline-block; font-size: 12px; font-weight: 500;
    padding: 2px 10px; border-radius: 99px;
    font-family: 'JetBrains Mono', monospace;
}
.score-pass { background: var(--color-background-success); color: var(--color-text-success); }
.score-fail { background: var(--color-background-danger);  color: var(--color-text-danger);  }

.delta-up   { color: var(--color-text-success); font-family: 'JetBrains Mono', monospace; font-size: 13px; }
.delta-down { color: var(--color-text-danger);  font-family: 'JetBrains Mono', monospace; font-size: 13px; }
.delta-flat { color: var(--color-text-secondary); font-family: 'JetBrains Mono', monospace; font-size: 13px; }

.matrix-cell {
    text-align: center; padding: 10px 6px;
    border: 0.5px solid var(--color-border-tertiary);
    border-radius: 6px; font-family: 'JetBrains Mono', monospace;
    font-size: 13px; font-weight: 500;
}
</style>
""", unsafe_allow_html=True)


# ── Effort levels ─────────────────────────────────────────────────────────────
EFFORT_LEVELS = {
    "high":  {"thinking_tokens": 5_000,  "label": "high",  "color": "#9ca3af"},
    "xhigh": {"thinking_tokens": 10_000, "label": "xhigh", "color": "#3b82f6"},
    "max":   {"thinking_tokens": 20_000, "label": "max",   "color": "#d97706"},
}
EFFORT_ORDER = ["high", "xhigh", "max"]

# ── Tasks ─────────────────────────────────────────────────────────────────────
TASKS = {
    "algo_hard": {
        "name": "Median of two sorted arrays",
        "category": "Algorithms",
        "order": 1,
        "prompt": """Implement findMedianSortedArrays(nums1, nums2) in Python with O(log(m+n)) time.

Requirements:
1. Must be O(log(m+n)) — a linear scan scores 0 on complexity criterion
2. Handle edge cases: empty arrays, single elements, odd and even total lengths
3. Include a test suite of at least 10 cases covering edge cases explicitly
4. Add inline comments explaining the binary search logic at each step

After writing the code, manually trace through nums1=[1,3], nums2=[2] step by step.
Expected: 2.0""",
        "criteria": [
            "O(log) binary search — not linear",
            "correct result on [1,3]/[2] trace",
            "10+ test cases with edge cases",
            "inline comments explaining logic",
        ],
    },
    "debug_race": {
        "name": "Concurrency bug + race condition",
        "category": "Debugging",
        "order": 2,
        "prompt": """Find and fix ALL bugs in this Python code. There are at least 3 bugs; at least one is a subtle race condition.

```python
import threading, time
from collections import defaultdict

class RateLimiter:
    def __init__(self, max_calls, period):
        self.max_calls = max_calls
        self.period = period
        self.calls = defaultdict(list)
        self.lock = threading.Lock()

    def is_allowed(self, client_id):
        now = time.time()
        self.calls[client_id] = [t for t in self.calls[client_id] if t > now - self.period]
        if len(self.calls[client_id]) < self.max_calls:
            self.calls[client_id].append(now)
            return True
        return False

    def reset(self, client_id):
        del self.calls[client_id]

limiter = RateLimiter(10, 60.0)

def worker(client_id, n):
    allowed = 0
    for _ in range(n):
        if limiter.is_allowed(client_id):
            allowed += 1
    print(f"{client_id}: {allowed}/{n}")

threads = [threading.Thread(target=worker, args=(f"c_{i}", 20)) for i in range(5)]
for t in threads: t.start()
for t in threads: t.join()
```

For each bug: identify the exact lines, explain the failure mode, provide the fix.
Then provide the complete corrected code.
Self-check: re-read your corrected code and explicitly confirm no bugs remain.""",
        "criteria": [
            "race condition identified and fixed",
            "all 3+ bugs found",
            "correct lock scope in fix",
            "explicit self-check step present",
        ],
    },
    "ml_impl": {
        "name": "Miniature autograd engine",
        "category": "ML Engineering",
        "order": 3,
        "prompt": """Implement a minimal autograd engine in pure Python (no numpy, no torch) supporting:
1. Scalar Value class with .grad attribute
2. Operations: +, *, -, /, **
3. .backward() using reverse-mode automatic differentiation
4. ReLU with correct subgradient at 0

Verify on this exact computation — show manual chain-rule working FIRST, then confirm engine matches:
```
x  = Value(2.0)
w1, b1 = Value(-3.0), Value(1.0)
w2, b2 = Value(0.5),  Value(-1.0)
h = (x * w1 + b1).relu()
y = h * w2 + b2
y.backward()
```

Implementation must handle:
- Topological sort for correct backward ordering
- Gradient accumulation (+=) for nodes used multiple times
- Show manual verification BEFORE the code, not after""",
        "criteria": [
            "correct backward pass with topo sort",
            "gradient accumulation (+=) implemented",
            "manual chain-rule verification shown first",
            "engine output matches manual result",
        ],
    },
}

TASK_ORDER = sorted(TASKS.keys(), key=lambda k: TASKS[k]["order"])

# ── Prompts ───────────────────────────────────────────────────────────────────
MEMORY_WRITE_PROMPT = """You just completed a coding task. Write a concise self-critique for your memory file.

Task: {task_name}
Your score: {score}/100
Judge feedback: {feedback}

Write 3-5 bullet points covering:
- Exactly what you got wrong or incomplete
- What habits or assumptions caused those mistakes
- Specific things to do differently on the NEXT task

Be honest and specific. This will be read before your next task.
Format as plain bullet points starting with -"""

MEMORY_READ_PREFIX = """Before starting, read your self-critique from previous tasks:

--- MEMORY ---
{memory}
--- END MEMORY ---

Apply these lessons explicitly as you work. Begin the task now.

"""

JUDGE_SYSTEM = """You are a strict code evaluator. Score the response on each criterion.
Return ONLY valid JSON, no markdown fences:
{"scores": {"criterion": 0-25}, "total": 0-100, "passed": true/false, "feedback": "one specific sentence"}
passed=true if total>=70."""

OPENROUTER_BASE_URL = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
DEFAULT_MODEL       = os.environ.get("OPENROUTER_MODEL", "anthropic/claude-opus-4-7")
JUDGE_MODEL         = os.environ.get("OPENROUTER_JUDGE_MODEL", DEFAULT_MODEL)


# ── Data model ────────────────────────────────────────────────────────────────
@dataclass
class TaskResult:
    run_id:          str   # e.g. "high_memory" or "xhigh_nomemory"
    effort:          str   # "high" | "xhigh" | "max"
    memory_enabled:  bool
    task_id:         str
    task_name:       str
    task_order:      int
    score:           float
    passed:          bool
    feedback:        str
    latency_s:       float
    input_tokens:    int
    output_tokens:   int
    thinking_tokens: int
    cost_usd:        float
    memory_used:     str
    memory_written:  str
    output_snippet:  str
    timestamp:       str


# ── Pricing ───────────────────────────────────────────────────────────────────
def calc_cost(inp, out, think):
    return inp * 5 / 1e6 + out * 25 / 1e6 + think * 25 / 1e6


def _assistant_text(msg) -> str:
    c = getattr(msg, "content", None)
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts = []
        for block in c:
            t = block.get("text") if isinstance(block, dict) else getattr(block, "text", None)
            if t:
                parts.append(t)
        return "\n".join(parts)
    return (c or "") if c is not None else ""


def _usage(resp) -> tuple[int, int, int]:
    u = getattr(resp, "usage", None)
    if not u:
        return 0, 0, 0
    inp   = int(getattr(u, "prompt_tokens", None)     or 0)
    out   = int(getattr(u, "completion_tokens", None) or 0)
    think = 0
    det   = getattr(u, "completion_tokens_details", None)
    if det:
        think = int(getattr(det, "reasoning_tokens", None) or 0)
    return inp, out, think


def _strip_fence(s: str) -> str:
    t = s.strip()
    if t.startswith("```"):
        t = t.removeprefix("```json").removeprefix("```").strip()
        if t.endswith("```"):
            t = t[:-3].strip()
    return t


# ── Client ────────────────────────────────────────────────────────────────────
def get_client() -> OpenAI | None:
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        return None
    headers = {}
    ref   = os.environ.get("OPENROUTER_HTTP_REFERER", "").strip()
    title = os.environ.get("OPENROUTER_APP_TITLE", "Opus 4.7 Memory x Effort Benchmark").strip()
    if ref:   headers["HTTP-Referer"] = ref
    if title: headers["X-Title"]      = title
    return OpenAI(base_url=OPENROUTER_BASE_URL, api_key=key,
                  **({"default_headers": headers} if headers else {}))


def active_model() -> str:
    m = (st.session_state.get("model_id") or "").strip()
    return m or DEFAULT_MODEL


# ── Core functions ────────────────────────────────────────────────────────────
def judge_response(client: OpenAI, task: dict, response: str) -> tuple[float, bool, str]:
    criteria_str = "\n".join(f"- {c} (0-25 pts)" for c in task["criteria"])
    r = client.chat.completions.create(
        model=active_model(),
        max_tokens=400,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user",   "content":
                f"Task:\n{task['prompt']}\n\nCriteria:\n{criteria_str}\n\nResponse:\n{response[:5000]}"},
        ],
    )
    raw = _assistant_text(r.choices[0].message)
    try:
        d = json.loads(_strip_fence(raw))
        return float(d["total"]), bool(d["passed"]), d.get("feedback", "")
    except Exception:
        return 50.0, False, "parse error"


def write_memory_entry(client: OpenAI, task_name: str, score: float, feedback: str) -> str:
    r = client.chat.completions.create(
        model=active_model(),
        max_tokens=300,
        messages=[{"role": "user", "content":
            MEMORY_WRITE_PROMPT.format(task_name=task_name, score=score, feedback=feedback)}],
    )
    return _assistant_text(r.choices[0].message).strip()


def run_single_task(client: OpenAI, task_id: str, task: dict,
                    effort: str, memory_content: str, memory_enabled: bool) -> TaskResult:
    thinking_tokens = EFFORT_LEVELS[effort]["thinking_tokens"]
    user_msg = (MEMORY_READ_PREFIX.format(memory=memory_content) if memory_content else "") + task["prompt"]

    t0 = time.perf_counter()
    try:
        resp = client.chat.completions.create(
            model=active_model(),
            max_tokens=6000,
            messages=[{"role": "user", "content": user_msg}],
            extra_body={"reasoning": {"max_tokens": thinking_tokens}},
        )
    except APIError:
        resp = client.chat.completions.create(
            model=active_model(),
            max_tokens=6000,
            messages=[{"role": "user", "content": user_msg}],
        )
    latency = time.perf_counter() - t0

    text_out          = _assistant_text(resp.choices[0].message)
    inp, out, think   = _usage(resp)
    score_val, passed, feedback = judge_response(client, task, text_out)

    mem_written = ""
    if memory_enabled:
        mem_written = write_memory_entry(client, task["name"], score_val, feedback)

    mem_suffix = "memory" if memory_enabled else "nomemory"
    return TaskResult(
        run_id          = f"{effort}_{mem_suffix}",
        effort          = effort,
        memory_enabled  = memory_enabled,
        task_id         = task_id,
        task_name       = task["name"],
        task_order      = task["order"],
        score           = score_val,
        passed          = passed,
        feedback        = feedback,
        latency_s       = latency,
        input_tokens    = inp,
        output_tokens   = out,
        thinking_tokens = think,
        cost_usd        = calc_cost(inp, out, think),
        memory_used     = memory_content,
        memory_written  = mem_written,
        output_snippet  = text_out[:600],
        timestamp       = datetime.now().isoformat(),
    )


# ── Session state ─────────────────────────────────────────────────────────────
if "results"      not in st.session_state: st.session_state.results      = []
if "memory_files" not in st.session_state: st.session_state.memory_files = {}  # keyed by effort
if "running"      not in st.session_state: st.session_state.running      = False


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Model")
    st.text_input("Model ID", key="model_id", value=DEFAULT_MODEL,
                  help="OpenRouter model ID — default set via OPENROUTER_MODEL env var")

    st.divider()
    st.markdown("### Run config")

    selected_efforts = st.multiselect(
        "Effort levels to run",
        options=EFFORT_ORDER,
        default=EFFORT_ORDER,
        help="Each effort level runs the full 3-task gauntlet twice (with + without memory)",
    )
    total_runs = len(selected_efforts) * 2 * len(TASK_ORDER)
    st.caption(f"Total API calls: **{total_runs}** task runs + {len(selected_efforts) * 2 * len(TASK_ORDER)} judge calls")

    st.divider()
    if st.button("Clear results + memory"):
        st.session_state.results      = []
        st.session_state.memory_files = {}
        st.rerun()

    if st.session_state.results:
        df_exp = pd.DataFrame([asdict(r) for r in st.session_state.results])
        st.download_button(
            "Export CSV",
            df_exp.to_csv(index=False),
            file_name=f"opus47_bench_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
        )


# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-eyebrow">claude opus 4.7 · openrouter · memory × effort benchmark</div>
</div>
""", unsafe_allow_html=True)


# ── Task cards ────────────────────────────────────────────────────────────────
st.markdown('<div class="phase-header">Task gauntlet</div>', unsafe_allow_html=True)
cols = st.columns(3)
for i, tid in enumerate(TASK_ORDER):
    t = TASKS[tid]
    with cols[i]:
        st.markdown(f"""
        <div class="task-card">
          <div class="task-num">Task {t['order']} of 3</div>
          <div class="task-name">{t['name']}</div>
          <div class="task-cat">{t['category']}</div>
        </div>""", unsafe_allow_html=True)

with st.expander("How it works", expanded=False):
    st.markdown("""
**For each effort level**, the harness runs the 3-task gauntlet **twice**:

**Memory run:** Task 1 cold → writes self-critique → Task 2 reads it → appends more critique → Task 3 reads everything accumulated

**No-memory run (control):** All 3 tasks run cold, no self-critique passed between them

**What the 2D matrix answers:**
- Does `xhigh` score higher than `high`? At what latency and cost premium?
- Does memory improve scores within each effort level?
- Is `high` + memory competitive with `xhigh` without memory? *(the most interesting finding)*
- At what effort level does memory stop mattering?

**Thinking token budgets:**
- `high` → 5,000 tokens
- `xhigh` → 10,000 tokens *(new in Opus 4.7)*
- `max` → 20,000 tokens
""")


# ── Run ───────────────────────────────────────────────────────────────────────
st.markdown("")
if st.button("▶ Run benchmark", disabled=st.session_state.running, type="primary"):
    client = get_client()
    if not client:
        st.error("Set OPENROUTER_API_KEY environment variable and restart the app.")
        st.stop()
    if not selected_efforts:
        st.error("Select at least one effort level in the sidebar.")
        st.stop()

    st.session_state.running = True

    total_steps = len(selected_efforts) * 2 * len(TASK_ORDER)
    prog        = st.progress(0.0)
    status      = st.empty()
    mem_live    = st.empty()
    step        = 0

    for effort in selected_efforts:
        for memory_enabled in [True, False]:
            accumulated = ""
            label = f"{effort} · {'with memory' if memory_enabled else 'no memory'}"

            for tid in TASK_ORDER:
                task = TASKS[tid]
                status.markdown(f"**{label} · Task {task['order']}/3:** {task['name']}…")

                result = run_single_task(
                    client, tid, task, effort,
                    memory_content=accumulated if memory_enabled else "",
                    memory_enabled=memory_enabled,
                )
                st.session_state.results.append(result)

                if memory_enabled and result.memory_written:
                    entry = f"\n\n[After Task {task['order']}: {task['name']}]\n{result.memory_written}"
                    accumulated += entry
                    st.session_state.memory_files[effort] = accumulated
                    mem_live.markdown(
                        f'<div class="memory-label">Memory file · {effort} run (live)</div>'
                        f'<div class="memory-box">{accumulated.strip()}</div>',
                        unsafe_allow_html=True,
                    )

                step += 1
                prog.progress(step / total_steps)

    st.session_state.running = False
    status.empty(); mem_live.empty(); prog.empty()
    st.success(f"✅ Done — {len(st.session_state.results)} task runs recorded.")
    st.rerun()


# ── Results ───────────────────────────────────────────────────────────────────
results = st.session_state.results
if not results:
    st.markdown("""
    <div style="text-align:center;padding:60px 0;color:var(--color-text-tertiary)">
      <div style="font-size:40px;margin-bottom:12px">🧠</div>
      <div style="font-size:16px;font-weight:500;margin-bottom:6px;color:var(--color-text-secondary)">No results yet</div>
      <div style="font-size:13px">Select effort levels in the sidebar and click ▶ Run benchmark</div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

df = pd.DataFrame([asdict(r) for r in results])
ran_efforts = [e for e in EFFORT_ORDER if e in df["effort"].unique()]


# ── Chart 1: Score trajectory per effort level ────────────────────────────────
st.markdown('<div class="phase-header">Score trajectory by effort level</div>', unsafe_allow_html=True)

task_labels = [f"T{TASKS[tid]['order']}: {TASKS[tid]['name']}" for tid in TASK_ORDER]

fig_score = go.Figure()
for effort in ran_efforts:
    color = EFFORT_LEVELS[effort]["color"]
    for mem in [True, False]:
        sub = df[(df["effort"] == effort) & (df["memory_enabled"] == mem)].sort_values("task_order")
        if sub.empty:
            continue
        mem_label = "memory" if mem else "no memory"
        fig_score.add_trace(go.Scatter(
            x=task_labels[:len(sub)],
            y=sub["score"].tolist(),
            name=f"{effort} · {mem_label}",
            mode="lines+markers",
            line=dict(color=color, width=2.5 if mem else 1.5,
                      dash="solid" if mem else "dash"),
            marker=dict(size=10 if mem else 7, color=color,
                        symbol="circle" if mem else "circle-open"),
            hovertemplate=f"<b>%{{x}}</b><br>Score: %{{y:.1f}}<extra>{effort} · {mem_label}</extra>",
        ))

fig_score.add_hline(y=70, line_dash="dot", line_color="#ef4444", line_width=1,
                    annotation_text="pass (70)", annotation_position="right",
                    annotation_font_size=11)
fig_score.update_layout(
    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    margin=dict(t=20, b=20, l=10, r=120), height=320,
    yaxis=dict(range=[0, 105], gridcolor="rgba(156,163,175,0.15)",
               tickcolor="rgba(0,0,0,0)", title="score / 100"),
    xaxis=dict(gridcolor="rgba(0,0,0,0)"),
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(0,0,0,0)", font_size=11),
    font=dict(family="IBM Plex Sans"),
)
st.plotly_chart(fig_score, use_container_width=True, config={"displayModeBar": False})


# ── Chart 2: Cost vs Score efficiency frontier ────────────────────────────────
st.markdown('<div class="phase-header">Efficiency frontier — score vs cost per task</div>', unsafe_allow_html=True)

fig_eff = go.Figure()
for effort in ran_efforts:
    color = EFFORT_LEVELS[effort]["color"]
    for mem in [True, False]:
        sub = df[(df["effort"] == effort) & (df["memory_enabled"] == mem)]
        if sub.empty:
            continue
        mem_label = "memory" if mem else "no memory"
        fig_eff.add_trace(go.Scatter(
            x=sub["cost_usd"].tolist(),
            y=sub["score"].tolist(),
            mode="markers",
            name=f"{effort} · {mem_label}",
            marker=dict(
                color=color, size=12 if mem else 9, opacity=0.85,
                symbol="circle" if mem else "circle-open",
                line=dict(width=1.5, color=color),
            ),
            text=[f"T{r}: {t}" for r, t in zip(sub["task_order"], sub["task_name"])],
            hovertemplate="<b>%{text}</b><br>Cost: $%{x:.5f}<br>Score: %{y:.1f}"
                          f"<extra>{effort} · {mem_label}</extra>",
        ))
fig_eff.update_layout(
    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
    margin=dict(t=20, b=20, l=10, r=120), height=320,
    xaxis=dict(title="cost (USD)", gridcolor="rgba(156,163,175,0.15)", tickcolor="rgba(0,0,0,0)"),
    yaxis=dict(title="score / 100", range=[0, 105], gridcolor="rgba(156,163,175,0.15)",
               tickcolor="rgba(0,0,0,0)"),
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(0,0,0,0)", font_size=11),
    font=dict(family="IBM Plex Sans"),
)
st.plotly_chart(fig_eff, use_container_width=True, config={"displayModeBar": False})


# ── Chart 3: Thinking tokens by effort ───────────────────────────────────────
c1, c2 = st.columns(2)

with c1:
    st.markdown('<div class="phase-header">Avg thinking tokens by effort</div>', unsafe_allow_html=True)
    fig_think = go.Figure()
    for mem in [True, False]:
        ys    = []
        xs    = []
        cols_ = []
        for effort in ran_efforts:
            sub = df[(df["effort"] == effort) & (df["memory_enabled"] == mem)]
            if sub.empty:
                continue
            xs.append(effort)
            ys.append(sub["thinking_tokens"].mean())
            cols_.append(EFFORT_LEVELS[effort]["color"])
        mem_label = "with memory" if mem else "no memory"
        fig_think.add_trace(go.Bar(
            x=xs, y=ys, name=mem_label,
            marker_color=cols_, opacity=1.0 if mem else 0.45,
            marker_line_width=0,
        ))
    fig_think.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=10, b=10, l=10, r=10), height=240, barmode="group",
        yaxis=dict(title="avg tokens", gridcolor="rgba(156,163,175,0.15)", tickcolor="rgba(0,0,0,0)"),
        xaxis=dict(tickcolor="rgba(0,0,0,0)"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font_size=11),
        font=dict(family="IBM Plex Sans"),
    )
    st.plotly_chart(fig_think, use_container_width=True, config={"displayModeBar": False})

with c2:
    st.markdown('<div class="phase-header">Avg latency by effort</div>', unsafe_allow_html=True)
    fig_lat = go.Figure()
    for mem in [True, False]:
        ys, xs, cols_ = [], [], []
        for effort in ran_efforts:
            sub = df[(df["effort"] == effort) & (df["memory_enabled"] == mem)]
            if sub.empty: continue
            xs.append(effort); ys.append(sub["latency_s"].mean())
            cols_.append(EFFORT_LEVELS[effort]["color"])
        fig_lat.add_trace(go.Bar(
            x=xs, y=ys, name="with memory" if mem else "no memory",
            marker_color=cols_, opacity=1.0 if mem else 0.45,
            marker_line_width=0,
        ))
    fig_lat.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=10, b=10, l=10, r=10), height=240, barmode="group",
        yaxis=dict(title="seconds", gridcolor="rgba(156,163,175,0.15)", tickcolor="rgba(0,0,0,0)"),
        xaxis=dict(tickcolor="rgba(0,0,0,0)"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font_size=11),
        font=dict(family="IBM Plex Sans"),
    )
    st.plotly_chart(fig_lat, use_container_width=True, config={"displayModeBar": False})


# ── Effort × Memory matrix ────────────────────────────────────────────────────
st.markdown('<div class="phase-header">Effort × memory matrix — avg score across all tasks</div>',
            unsafe_allow_html=True)

matrix_cols = st.columns([2] + [1] * len(ran_efforts))
matrix_cols[0].markdown("**Memory**")
for i, effort in enumerate(ran_efforts):
    matrix_cols[i + 1].markdown(
        f'<span class="effort-pill effort-{effort}">{effort}</span>',
        unsafe_allow_html=True,
    )

for mem, mem_label in [(True, "with memory"), (False, "no memory")]:
    row_cols = st.columns([2] + [1] * len(ran_efforts))
    b_cls = "run-mem" if mem else "run-nomem"
    row_cols[0].markdown(
        f'<span class="run-badge {b_cls}">{mem_label}</span>',
        unsafe_allow_html=True,
    )
    for i, effort in enumerate(ran_efforts):
        sub = df[(df["effort"] == effort) & (df["memory_enabled"] == mem)]
        if sub.empty:
            row_cols[i + 1].markdown("`—`")
            continue
        avg_score = sub["score"].mean()
        avg_cost  = sub["cost_usd"].mean()
        score_color = (
            "var(--color-text-success)" if avg_score >= 90
            else "var(--color-text-warning)" if avg_score >= 70
            else "var(--color-text-danger)"
        )
        row_cols[i + 1].markdown(
            f'<div style="font-family:\'JetBrains Mono\',monospace;font-size:15px;'
            f'font-weight:500;color:{score_color}">{avg_score:.1f}</div>'
            f'<div style="font-size:11px;color:var(--color-text-tertiary)">${avg_cost:.4f}/task</div>',
            unsafe_allow_html=True,
        )

# key insight row
if len(ran_efforts) >= 2:
    st.markdown("")
    for mem in [True, False]:
        scores_by_effort = {}
        for effort in ran_efforts:
            sub = df[(df["effort"] == effort) & (df["memory_enabled"] == mem)]
            if not sub.empty:
                scores_by_effort[effort] = sub["score"].mean()
        if len(scores_by_effort) >= 2:
            efforts_sorted = sorted(scores_by_effort, key=scores_by_effort.get, reverse=True)
            best_e  = efforts_sorted[0]
            worst_e = efforts_sorted[-1]
            delta   = scores_by_effort[best_e] - scores_by_effort[worst_e]
            mem_str = "with memory" if mem else "no memory"
            if delta > 1:
                st.caption(
                    f"↑ {'With memory' if mem else 'No memory'}: `{best_e}` scores "
                    f"{delta:.1f} pts higher than `{worst_e}` on average"
                )


# ── Memory files per effort ───────────────────────────────────────────────────
if st.session_state.memory_files:
    st.markdown('<div class="phase-header">Accumulated memory files</div>', unsafe_allow_html=True)
    for effort, mem_text in st.session_state.memory_files.items():
        with st.expander(f"session_memory.md · {effort} run", expanded=False):
            st.markdown(
                f'<div class="memory-box">{mem_text.strip()}</div>',
                unsafe_allow_html=True,
            )


# ── Memory delta table ────────────────────────────────────────────────────────
has_both_modes = (
    df["memory_enabled"].any() and (~df["memory_enabled"]).any()
) if len(df) > 0 else False

if has_both_modes:
    st.markdown('<div class="phase-header">Memory delta per effort level</div>', unsafe_allow_html=True)
    st.caption("Score change from adding memory at each effort level, per task")

    h0, *hcols = st.columns([2.5] + [1.2] * len(ran_efforts))
    h0.caption("Task")
    for i, effort in enumerate(ran_efforts):
        hcols[i].markdown(
            f'<span class="effort-pill effort-{effort}">{effort}</span>',
            unsafe_allow_html=True,
        )

    for tid in TASK_ORDER:
        task      = TASKS[tid]
        r0, *rcols = st.columns([2.5] + [1.2] * len(ran_efforts))
        r0.markdown(f"**T{task['order']}** {task['name']}")
        for i, effort in enumerate(ran_efforts):
            m_row = df[(df["effort"] == effort) & (df["memory_enabled"] == True)  & (df["task_id"] == tid)]
            n_row = df[(df["effort"] == effort) & (df["memory_enabled"] == False) & (df["task_id"] == tid)]
            if m_row.empty or n_row.empty:
                rcols[i].markdown("`—`")
                continue
            delta = m_row.iloc[0]["score"] - n_row.iloc[0]["score"]
            cls   = "delta-up" if delta > 2 else "delta-down" if delta < -2 else "delta-flat"
            sign  = "+" if delta >= 0 else ""
            rcols[i].markdown(
                f'<span class="{cls}">{sign}{delta:.1f}</span>',
                unsafe_allow_html=True,
            )


# ── Per-task detail ───────────────────────────────────────────────────────────
st.markdown('<div class="phase-header">Per-task detail</div>', unsafe_allow_html=True)

for tid in TASK_ORDER:
    task     = TASKS[tid]
    task_res = [r for r in results if r.task_id == tid]
    if not task_res:
        continue

    with st.expander(f"Task {task['order']} — {task['name']}  ({task['category']})", expanded=False):
        for effort in ran_efforts:
            for mem_enabled in [True, False]:
                r_list = [r for r in task_res if r.effort == effort and r.memory_enabled == mem_enabled]
                if not r_list:
                    continue
                r     = r_list[0]
                b_cls = "run-mem" if mem_enabled else "run-nomem"
                b_lbl = "with memory" if mem_enabled else "no memory"
                s_cls = "score-pass" if r.passed else "score-fail"

                st.markdown(
                    f'<span class="effort-pill effort-{effort}">{effort}</span>&nbsp;'
                    f'<span class="run-badge {b_cls}">{b_lbl}</span>&nbsp;'
                    f'<span class="score-pill {s_cls}">{r.score:.0f}/100 · {"pass" if r.passed else "fail"}</span>',
                    unsafe_allow_html=True,
                )
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Latency",         f"{r.latency_s:.1f}s")
                c2.metric("Cost",            f"${r.cost_usd:.4f}")
                c3.metric("Thinking tokens", f"{r.thinking_tokens:,}")
                c4.metric("Total tokens",    f"{r.input_tokens + r.output_tokens:,}")

                if r.memory_used:
                    st.markdown("**Memory read before this task:**")
                    st.markdown(
                        f'<div class="memory-box" style="font-size:11px">{r.memory_used.strip()}</div>',
                        unsafe_allow_html=True,
                    )
                if r.memory_written:
                    st.markdown("**Self-critique written after this task:**")
                    st.markdown(
                        f'<div class="memory-box" style="font-size:11px">{r.memory_written.strip()}</div>',
                        unsafe_allow_html=True,
                    )
                st.markdown(f"**Judge feedback:** {r.feedback}")
                st.markdown("**Output snippet:**")
                st.code(r.output_snippet[:700], language="python")
                st.divider()