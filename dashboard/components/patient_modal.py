import streamlit as st
import datetime
import uuid
import time

@st.dialog("Patient Intake Form")
def render_patient_modal(patient=None):
    is_edit = patient is not None
    
    # Initialize session state for auto-fillable fields
    prefix = "edit_" if is_edit else "add_"
    
    if f"{prefix}hr" not in st.session_state:
        st.session_state[f"{prefix}hr"] = float(patient["vitals"]["HR"]) if is_edit else 75.0
        st.session_state[f"{prefix}sbp"] = float(patient["vitals"]["SBP"]) if is_edit else 120.0
        st.session_state[f"{prefix}dbp"] = float(patient["vitals"]["DBP"]) if is_edit else 80.0
    
    if "show_camera" not in st.session_state:
        st.session_state.show_camera = False
        
    name = st.text_input("Patient Name", value=patient["name"] if is_edit else "", placeholder="e.g. John Doe")

    
    st.markdown("---")
    st.markdown("**Vitals**")
    st.info("You can input vitals manually, or use the camera to extract them live.")
    
    if st.button("📸 Auto-Fill Vitals via Live Camera", use_container_width=True):
        if not name.strip():
            st.warning("⚠️ Please fill the Patient Name first before scanning vitals.")
        else:
            st.session_state.show_camera = not st.session_state.show_camera
            st.rerun()
            
    if st.session_state.show_camera:
        from streamlit_webrtc import webrtc_streamer, WebRtcMode
        rppg = st.session_state.rppg
        is_demo = getattr(rppg, 'is_demo', True)

        if is_demo:
            with st.spinner("Demo Mode Active. Simulating scan..."):
                time.sleep(2)
                st.session_state[f"{prefix}hr"] = 78.5
                st.session_state[f"{prefix}sbp"] = 120.0
                st.session_state[f"{prefix}dbp"] = 80.0
                st.session_state.show_camera = False
                st.toast("✅ Vitals simulated and filled!", icon="✅")
                st.rerun()
        else:
            st.markdown("##### 📷 Live Face Scan")
            ctx = webrtc_streamer(
                key="autofill_camera",
                mode=WebRtcMode.SENDRECV,
                video_processor_factory=rppg.__class__,
                media_stream_constraints={"video": True, "audio": False},
                async_processing=True,
            )
            processor = ctx.video_processor
            if processor:
                features = processor.get_feature_vector()
                hr = features.get("hr_bpm")
                if hr:
                    col1, col2 = st.columns([1, 1])
                    with col1:
                        st.metric("Detected HR", f"{hr:.1f} BPM")
                    with col2:
                        if st.button("Save & Close Camera", type="primary", use_container_width=True):
                            st.session_state[f"{prefix}hr"] = float(hr)
                            st.session_state[f"{prefix}sbp"] = float(features['sbp_estimated'])
                            st.session_state[f"{prefix}dbp"] = float(features['dbp_estimated'])
                            st.session_state.show_camera = False
                            st.toast("✅ Vitals captured successfully!", icon="✅")
                            st.rerun()
                else:
                    st.info("Initializing sensors... Please hold still and look at the camera.")
            
            # Auto-rerun to poll the processor
            time.sleep(1)
            st.rerun()
    
    # Vitals Inputs (Auto-fillable)
    col1, col2 = st.columns(2)
    with col1:
        hr = st.number_input("Heart Rate", key=f"{prefix}hr", format="%.1f")
        sbp = st.number_input("Systolic BP", key=f"{prefix}sbp", format="%.1f")
    with col2:
        spo2 = st.number_input("SpO2 (%)", value=float(patient["vitals"]["Saturation"]) if is_edit else 98.0, format="%.1f")
        dbp = st.number_input("Diastolic BP", key=f"{prefix}dbp", format="%.1f")
        
    st.markdown("---")
    st.markdown("**Other Information (Manual)**")
    
    col3, col4 = st.columns(2)
    with col3:
        age = st.number_input("Age", min_value=0, max_value=120, value=int(patient["age"]) if is_edit else 45)
        bt = st.number_input("Temp (C)", value=float(patient["vitals"]["BT"]) if is_edit else 37.0, format="%.1f")
    with col4:
        sex_options = ["Male", "Female"]
        default_sex_idx = sex_options.index(patient["sex"]) if is_edit else 0
        sex = st.selectbox("Sex", sex_options, index=default_sex_idx)
        rr = st.number_input("Resp Rate", value=float(patient["vitals"]["RR"]) if is_edit else 16.0, format="%.1f")
        
    complaint = st.text_input("Chief Complaint", value=patient["complaint"] if is_edit else "", placeholder="e.g. Chest Pain")
        
    if st.button("Save Patient Profile", type="primary", use_container_width=True):
        if not name:
            st.error("Name is required.")
            return
            
        features = {
            "Age": float(age),
            "Sex": 0 if sex == "Male" else 1,
            "HR": float(hr),
            "SBP": float(sbp),
            "DBP": float(dbp),
            "RR": float(rr),
            "BT": float(bt),
            "Saturation": float(spo2)
        }
        
        predictor = st.session_state.predictor
        prediction = predictor.predict({}, patient_profile=features)
        
        patient_id = patient["id"] if is_edit else f"PT-{str(uuid.uuid4())[:6].upper()}"
        time_added = patient["time_added"] if is_edit else datetime.datetime.now().strftime("%I:%M %p")
        
        new_record = {
            "id": patient_id,
            "name": name,
            "age": age,
            "sex": sex,
            "complaint": complaint,
            "vitals": features,
            "risk_tier": prediction["risk_tier"],
            "color": prediction["color_code"],
            "time_added": time_added
        }
        
        if is_edit:
            # Remove old record
            st.session_state.patients = [p for p in st.session_state.patients if p["id"] != patient_id]
        
        st.session_state.patients.append(new_record)
        
        # Cleanup state
        for k in [f"{prefix}hr", f"{prefix}sbp", f"{prefix}dbp"]:
            if k in st.session_state:
                del st.session_state[k]
                
        st.rerun()
