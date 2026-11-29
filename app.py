import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

st.set_page_config(page_title="Educational Pharmacokinetic Simulation")
st.title("منصة المحاكاة التعليمية للحركية الدوائية")
st.caption("نموذج افتراضي تعليمي، وليس أداة لتوصيات الجرعات العلاجية")
sex = st.selectbox("الجنس", ["أنثى", "ذكر"])
weight = st.slider("الوزن (kg)", 30.0, 140.0, 65.0)
age = st.slider("العمر (سنة)", 18, 80, 30)
dose = st.number_input("الجرعة الافتراضية (mg)", 10., 2000., 500.)
infusion = st.slider("مدة الإدخال (h)", 0.1, 4.0, 0.5)

# Hypothetical formulae, calibrated to the educational example only.
V1 = 12.46 * (weight / 65.0)
sex_factor = 1.00 if sex == "أنثى" else 1.05
CL = 3.41 * (weight/65.)**0.75 * (1.-0.005*(age-30)) * sex_factor
V2, Q = 25.0, 3.5

def rhs(t, y, is_infusing):
    C1, C2 = y
    rate = dose/infusion if is_infusing else 0.0
    return [(rate-(CL+Q)*C1+Q*C2)/V1, Q*(C1-C2)/V2]

if st.button("تشغيل المحاكاة"):
    sol_a = solve_ivp(lambda t,y: rhs(t,y,True),
        (0., infusion), (0.,0.), dense_output=True,
        rtol=1e-9, atol=1e-11)
    sol_b = solve_ivp(lambda t,y: rhs(t,y,False),
        (infusion,24.), sol_a.y[:,-1], dense_output=True,
        rtol=1e-9, atol=1e-11)
    times = np.sort(np.unique(np.r_[np.linspace(0.,24.,800), infusion]))
    Y = np.stack([sol_a.sol(t) if t <= infusion else sol_b.sol(t)
                  for t in times])
    peak_t = times[np.argmax(Y[:,0])]
    peak_c = Y[:,0].max()
    st.write(f"V1 = {V1:.2f} L, V2 = {V2:.2f} L")
    st.write(f"CL = {CL:.2f} L/h, Q = {Q:.2f} L/h")
    st.metric("أعلى تركيز مركزي (mg/L)",f"{peak_c:.2f}")
    st.metric("زمن أعلى تركيز (h)",f"{peak_t:.2f}")
    fig, ax = plt.subplots()
    ax.plot(times, Y[:,0], label="Central compartment")
    ax.plot(times, Y[:,1], label="Peripheral compartment")
    ax.set(xlabel="Time (h)", ylabel="Concentration (mg/L)")
    ax.legend(); ax.grid(alpha=.2); st.pyplot(fig)
