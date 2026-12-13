
import streamlit as st, traceback
from streamlit_gsheets import GSheetsConnection
conn = st.connection("gsheets", type=GSheetsConnection)
try:
    df = conn.read(worksheet=0, ttl=0)
    st.write("READ OK", df.shape)
except Exception as e:
    st.write("READ FAIL", type(e).__name__, str(e)[:300])
try:
    out = pd.DataFrame({"month": ["June"], "audio": ["x"]})
    conn.update(worksheet=0, data=out)
    st.write("UPDATE OK")
except Exception as e:
    st.write("UPDATE FAIL", type(e).__name__, str(e)[:300])
