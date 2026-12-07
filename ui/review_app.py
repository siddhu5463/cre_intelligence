"""Streamlit review queue: document page on the left, extracted fields with their quotes on the
right, Approve / Edit / Reject with a reason. Talks to the REST API.

Run: CRE_API_URL=http://localhost:8000 CRE_API_KEY=<reviewer key> streamlit run ui/review_app.py
"""

from __future__ import annotations

import json
import os

import httpx
import streamlit as st

API = os.getenv("CRE_API_URL", "http://localhost:8000")
st.set_page_config(page_title="CRE review queue", layout="wide")
key = st.sidebar.text_input("Reviewer API key", value=os.getenv("CRE_API_KEY", ""), type="password")
headers = {"X-API-Key": key}


def api(method: str, path: str, **kw):
    r = httpx.request(method, f"{API}{path}", headers=headers, timeout=60, **kw)
    if r.status_code >= 400:
        st.error(f"{r.status_code}: {r.text}")
        return None
    return r.json()


st.title("Review queue")
if not key:
    st.info("Enter a reviewer API key in the sidebar.")
    st.stop()

status = st.sidebar.selectbox("Status", ["pending", "approved", "applied", "rejected"])
tasks = api("GET", f"/v1/reviews?status={status}&limit=200") or []
st.sidebar.write(f"{len(tasks)} task(s)")
if not tasks:
    st.success("Nothing to review.")
    st.stop()

labels = [f"{t['record_type']} · {t['record_id']} · conf {t['confidence']}" for t in tasks]
task = tasks[st.sidebar.radio("Task", range(len(tasks)), format_func=lambda i: labels[i])]

st.subheader(f"{task['record_type']} → {task['record_id']}")
st.caption(
    f"agent {task['agent_name']} v{task['agent_version']} · prompt {task['prompt_version']} · "
    f"confidence {task['confidence']}"
)
if task.get("reason"):
    st.warning("Escalated because: " + task["reason"])

left, right = st.columns([1, 1])
evidence = task.get("evidence") or []
with left:
    st.markdown("#### Source")
    doc_id = next((e.get("doc_id") for e in evidence if e.get("doc_id")), None)
    if doc_id:
        pages = sorted({e["page"] for e in evidence if e.get("page")})
        page = st.selectbox("Page", pages) if pages else None
        if page:
            try:
                import pymupdf

                from cre.tools.documents import parsed_from_db

                doc = parsed_from_db(doc_id)
                text = next(p.text for p in doc.pages if p.page == page)
                for e in evidence:  # highlight cited quotes on this page
                    if e.get("page") == page and e.get("quote"):
                        text = text.replace(e["quote"], f"**:orange[{e['quote']}]**")
                st.markdown(text)
                _ = pymupdf  # page images could be rendered with pymupdf Page.get_pixmap()
            except Exception as exc:  # UI may run without DB access
                st.info(f"Page text unavailable here ({exc}); quotes are listed on the right.")
    else:
        for e in evidence:
            st.json(e)

with right:
    st.markdown("#### Proposed change")
    change = dict(task["change_set"])
    change.pop("citations", None)
    edited = st.text_area(
        "Change set (edit to correct values)", json.dumps(change, indent=2, default=str), height=320
    )
    st.markdown("#### Citations")
    for e in evidence:
        if e.get("field"):
            ok = "✅" if e.get("verified") else "⚠️"
            st.markdown(f"{ok} **{e['field']}** p.{e.get('page')}: “{e.get('quote')}”")
    note = st.text_input("Reason / note")
    if status == "pending":
        c1, c2, c3 = st.columns(3)
        if c1.button("Approve", type="primary"):
            st.write(
                api("POST", f"/v1/reviews/{task['id']}/decision", json={"decision": "approve", "note": note})
            )
        if c2.button("Save edits & approve"):
            edits = {k: v for k, v in json.loads(edited).items() if change.get(k) != v}
            st.write(
                api(
                    "POST",
                    f"/v1/reviews/{task['id']}/decision",
                    json={"decision": "edit", "edits": edits, "note": note},
                )
            )
        if c3.button("Reject"):
            st.write(
                api("POST", f"/v1/reviews/{task['id']}/decision", json={"decision": "reject", "note": note})
            )
    if task.get("record_id"):
        with st.expander("Audit history"):
            st.json(api("GET", f"/v1/audit?record_id={task['record_id']}") or [])
