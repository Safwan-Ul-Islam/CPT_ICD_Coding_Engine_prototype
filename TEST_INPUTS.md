# Test Inputs — Specialty Classifier
Use these notes to test `test_model.py`. Copy any note, paste it when prompted.
Expected specialty is listed for each — use it to check if the model is correct.

---

## Cardiovascular / Pulmonary
**Expected:** `cardiovascular_pulmonary`

```
Patient is a 62-year-old male with acute chest pain radiating to the left arm and jaw. ECG shows ST elevation in leads II, III, and aVF. Troponin I is elevated at 3.2 ng/mL. History of hypertension, hyperlipidemia, and smoking. Assessment: Inferior STEMI. Plan: emergent cardiac catheterization, aspirin 325mg, heparin drip, clopidogrel loading dose.
```

```
Patient presents with progressive shortness of breath on exertion over the past 3 months. BNP elevated at 890. Echo shows EF of 30%, dilated left ventricle. Bilateral crackles at lung bases. Pedal edema 2+. Assessment: New onset heart failure with reduced ejection fraction. Plan: start lisinopril, carvedilol, furosemide, restrict fluid to 1.5L/day.
```

---

## Orthopedic
**Expected:** `orthopedic`

```
Patient is a 45-year-old female presenting with right knee pain following a twisting injury during soccer. MRI reveals a complete ACL tear with medial meniscus involvement. ROM is limited to 90 degrees of flexion. No neurovascular compromise. Assessment: ACL rupture, medial meniscal tear. Plan: surgical reconstruction, pre-op physical therapy, ice and elevation.
```

```
55-year-old male with chronic low back pain radiating down the left leg to the foot. Positive straight leg raise at 45 degrees on the left. MRI shows L4-L5 disc herniation with nerve root compression. Assessment: Lumbar disc herniation with radiculopathy. Plan: epidural steroid injection, physical therapy, consider surgical consult if no improvement in 6 weeks.
```

---

## Neurology
**Expected:** `neurology`

```
Patient is a 38-year-old female with a 5-year history of migraines presenting with a severe throbbing headache, photophobia, phonophobia, and nausea. No focal neurological deficits. Normal CT head. Assessment: Migraine without aura. Plan: sumatriptan 100mg, ondansetron for nausea, dark quiet room, follow up in neurology clinic.
```

```
72-year-old male brought in by family for sudden onset right-sided weakness and slurred speech lasting 2 hours that spontaneously resolved. NIHSS 0 on presentation. MRI DWI shows no acute infarct. Assessment: Transient ischemic attack. Plan: aspirin, atorvastatin, blood pressure control, carotid Doppler, cardiac monitoring, neurology follow up in 48 hours.
```

---

## Psychiatry / Psychology
**Expected:** `psychiatry`

```
27-year-old female presents with 4-month history of depressed mood, anhedonia, hypersomnia, weight gain of 12 pounds, difficulty concentrating, and passive suicidal ideation without plan or intent. PHQ-9 score 19. No prior psychiatric history. Assessment: Major depressive disorder, severe, without psychotic features. Plan: start sertraline 50mg, weekly CBT referral, safety plan discussed.
```

```
19-year-old male referred for evaluation of inattention, impulsivity, and academic failure. Symptoms present since childhood. Conners rating scale elevated. No anxiety or mood disorder. Assessment: ADHD, combined presentation. Plan: methylphenidate 10mg twice daily, behavioral therapy, academic accommodations letter.
```

---

## Gastroenterology
**Expected:** `gastroenterology`

```
Patient is a 50-year-old male presenting for screening colonoscopy. Family history of colon cancer in father at age 55. Procedure performed under conscious sedation. Two polyps found in the sigmoid colon, both removed via polypectomy. Pathology sent. Assessment: Sigmoid colon polyps, adenomatous. Plan: high fiber diet, repeat colonoscopy in 3 years.
```

```
35-year-old female with 6-month history of epigastric pain, bloating, and early satiety. H. pylori stool antigen positive. Upper endoscopy shows gastric ulcer 1.2cm on lesser curvature. Assessment: Gastric ulcer, H. pylori positive. Plan: triple therapy — omeprazole, amoxicillin, clarithromycin for 14 days, repeat endoscopy in 8 weeks.
```

---

## Radiology
**Expected:** `radiology`

```
CT abdomen and pelvis with contrast: Appendix is dilated measuring 1.1cm in diameter with periappendiceal fat stranding and a small amount of free fluid in the right lower quadrant. No perforation identified. Impression: Acute appendicitis. Recommend surgical consultation.
```

```
MRI brain without contrast: There is a 2.3cm ring-enhancing lesion in the right frontal lobe with surrounding vasogenic edema and midline shift of 4mm to the left. Differential includes high-grade glioma versus metastatic disease. Recommend MRI with contrast and neurosurgery referral.
```

---

## Obstetrics / Gynecology
**Expected:** `obstetrics_gynecology`

```
Patient is a 28-year-old G2P1 at 36 weeks gestation presenting for routine prenatal visit. Blood pressure 148/96, urine dip 2+ protein. Fetal heart tones 142 bpm. Fundal height 36cm. Significant facial and lower extremity edema. Assessment: Preeclampsia with severe features. Plan: admit for monitoring, magnesium sulfate, betamethasone, consider delivery.
```

```
32-year-old female presents with 3-month history of heavy menstrual bleeding and pelvic pressure. Ultrasound shows a 6cm intramural fibroid. Hemoglobin 9.2g/dL. Assessment: Uterine fibroid with menorrhagia and iron deficiency anemia. Plan: iron supplementation, GnRH agonist, discuss myomectomy vs hysterectomy options.
```

---

## Endocrinology
**Expected:** `other_rare` *(merged in v6 — too few training samples)*

```
Patient is a 54-year-old male with type 2 diabetes presenting for 3-month follow-up. HbA1c 9.8%, up from 8.4%. Fasting glucose 218. Blood pressure 142/88. LDL 138. Reports poor dietary compliance and missed doses of metformin. Assessment: Uncontrolled T2DM with hypertension and hyperlipidemia. Plan: add glipizide 5mg, intensify dietary counseling, increase lisinopril, start atorvastatin 40mg.
```

```
22-year-old female presenting with weight gain of 25 pounds over 6 months, fatigue, cold intolerance, constipation, and dry skin. TSH 12.4 mIU/L, free T4 0.6 ng/dL. Assessment: Hypothyroidism. Plan: levothyroxine 50mcg daily, recheck TSH in 6 weeks, dietary counseling.
```

---

## Urology
**Expected:** `urology`

```
68-year-old male presenting with urinary hesitancy, weak stream, nocturia x3, and incomplete bladder emptying for 12 months. PSA 1.8. Digital rectal exam shows smooth, enlarged prostate. Post-void residual 120mL. Assessment: Benign prostatic hyperplasia. Plan: tamsulosin 0.4mg daily, avoid anticholinergics, bladder diary, follow up in 3 months.
```

```
Patient is a 35-year-old male with sudden onset severe left flank pain radiating to the groin, nausea, and hematuria. CT KUB shows a 5mm calculus at the left ureterovesical junction. Assessment: Ureteral calculus. Plan: IV ketorolac, IV fluids, tamsulosin for medical expulsive therapy, strain urine, urology follow up in 1 week.
```

---

## Dermatology
**Expected:** `dermatology`

```
Patient is a 45-year-old male with a 6-month history of a changing mole on his back. Dermoscopy shows irregular borders, multiple colors, and atypical pigment network. Lesion is 8mm. Assessment: Suspicious melanocytic lesion, rule out melanoma. Plan: excisional biopsy with 2mm margins, pathology.
```

---

## Pediatrics
**Expected:** `pediatrics`

```
6-year-old male brought in by mother for fever of 39.2C for 3 days, sore throat, and difficulty swallowing. Rapid strep test positive. Tonsils 3+ with exudate. No drooling or stridor. Assessment: Streptococcal pharyngitis. Plan: amoxicillin 250mg twice daily for 10 days, acetaminophen for fever, return if symptoms worsen.
```

---

## Emergency Room
**Expected:** `emergency`

```
45-year-old unrestrained driver involved in high-speed MVC. GCS 14 on arrival. BP 88/60, HR 124. FAST exam positive in Morrison's pouch. Chest x-ray shows left pneumothorax. Assessment: Hemorrhagic shock, splenic laceration, left pneumothorax. Plan: two large bore IVs, massive transfusion protocol, left chest tube, emergent surgery consult.
```

---

---

# Hardest Classes (v6 — F1 = 0.00–0.67)
Use these to specifically stress-test the classes the model struggles most with.

---

## Emergency
**Expected:** `emergency`
*(Model often confuses with surgery or general_medicine — watch top-3)*

```
32-year-old female brought in by ambulance after collapsing at work. Witnessed loss of consciousness for 90 seconds. On arrival GCS 15, BP 90/60, HR 112, diaphoretic. 12-lead ECG shows wide-complex tachycardia at 180bpm. IV access obtained, synchronized cardioversion performed. Assessment: Ventricular tachycardia with hemodynamic instability. Plan: amiodarone infusion, cardiology stat consult, ICU admission, defibrillator at bedside.
```

```
18-year-old male with known peanut allergy brought in by EMS after accidental peanut ingestion at a restaurant. Diffuse urticaria, stridor, SpO2 90% on room air, BP 78/50. Assessment: Anaphylactic shock. Plan: epinephrine 0.3mg IM, diphenhydramine, methylprednisolone, 1L NS bolus, airway monitoring, observation for biphasic reaction.
```

---

## Discharge Summary
**Expected:** `discharge_summary`
*(Model sometimes predicts the primary diagnosis specialty instead)*

```
DISCHARGE SUMMARY. Patient: 67-year-old male. Admission diagnosis: Community-acquired pneumonia. Hospital course: Patient admitted with fever, productive cough, and hypoxia. Started on ceftriaxone and azithromycin. Blood cultures negative. Improved on day 3, transitioned to oral antibiotics. Discharge condition: Stable. Discharge medications: Azithromycin 250mg daily x5 days, albuterol inhaler PRN. Follow-up: Primary care in 1 week, repeat CXR in 6 weeks.
```

```
DISCHARGE SUMMARY. Patient: 58-year-old female admitted for elective total knee replacement. Procedure performed without complications. Physical therapy initiated POD1. Hemoglobin stable at 10.2. DVT prophylaxis with enoxaparin. Discharged POD3 to home with walker. Discharge instructions: Weight-bearing as tolerated, ice 20 minutes 4x/day, wound care. Follow-up: Orthopedic clinic in 2 weeks.
```

---

## IME / QME
**Expected:** `ime_qme`
*(Independent/Qualified Medical Evaluation — legal/workers' comp format)*

```
INDEPENDENT MEDICAL EXAMINATION. Claimant: 44-year-old male, assembly line worker. Date of injury: 10/12/2023. Chief complaint: Right shoulder pain following lifting incident at work. Review of records completed. Physical examination performed. Diagnosis: Rotator cuff tendinopathy, causally related to the described mechanism of injury. Apportionment: 80% industrial, 20% pre-existing degenerative changes. Work restrictions: No lifting greater than 10 pounds overhead. MMI has been reached. Permanent impairment rating: 8% whole person impairment per AMA Guides 5th edition.
```

---

## General Medicine
**Expected:** `general_medicine`
*(Broad notes — model may prefer more specific specialties)*

```
52-year-old male presenting for annual wellness exam. PMH: Hypertension, hyperlipidemia, GERD. Current medications: lisinopril 10mg, atorvastatin 20mg, omeprazole 20mg. Vitals: BP 128/82, HR 72, BMI 27.4. Physical exam unremarkable. Labs: LDL 98, HbA1c 5.6%, TSH normal. Colonoscopy up to date. Assessment: Well-controlled hypertension and hyperlipidemia. Plan: continue current medications, repeat labs in 12 months, influenza vaccine given, counsel on diet and exercise.
```

---

## Autopsy
**Expected:** `autopsy`

```
AUTOPSY REPORT. Decedent: 71-year-old male. Cause of death: Acute myocardial infarction due to severe atherosclerotic coronary artery disease. Gross findings: Heart weight 520g (normal 300-350g). Left anterior descending artery 95% stenosed with acute plaque rupture and superimposed thrombus. Left ventricular wall thinning with pallor of anterior wall consistent with acute infarct. Microscopic findings: Coagulative necrosis of myocardium with neutrophilic infiltration, consistent with 12-24 hour old infarct. Toxicology: Negative.
```

---

## Physical Medicine / Rehabilitation
**Expected:** `physical_medicine`

```
Patient is a 55-year-old male referred for physiatry evaluation following CVA with residual left hemiparesis 6 weeks ago. Currently ambulatory with quad cane, left grip strength 2/5, spasticity in left upper extremity. Functional assessment: Dependent for bathing and dressing. Assessment: Left hemiplegia post-ischemic stroke, spasticity. Plan: Botox injections to left biceps and wrist flexors, aggressive PT/OT 5x/week, constraint-induced movement therapy, reassess for inpatient rehab candidacy in 2 weeks.
```

---

## Dermatology
**Expected:** `dermatology`
*(Currently F1=0 — model has very few training examples)*

```
35-year-old female with 8-month history of scaly erythematous plaques on bilateral elbows, knees, and scalp. Plaques are well-demarcated with silvery scale. Nail pitting noted. Family history of psoriasis in mother. Assessment: Plaque psoriasis, moderate-severe. Plan: clobetasol 0.05% ointment for body, calcipotriene for scalp, dermatology referral for biologic therapy consideration.
```

```
14-year-old male with 2-year history of recurrent eczematous rash in antecubital and popliteal fossae, neck, and periorbital area. Intensely pruritic, worse in winter. IgE elevated at 480. Skin barrier dysfunction noted. Assessment: Atopic dermatitis, moderate. Plan: triamcinolone 0.1% ointment, moisturize with ceramide-based cream twice daily, avoid known triggers, hydroxyzine at night for pruritus.
```

---

# Easiest Classes (v6 — F1 = 1.00)
These are the specialties the model predicts perfectly. Use to confirm baseline confidence.

---

## Bariatrics
**Expected:** `bariatrics`

```
Patient is a 42-year-old female with BMI 47.2, presenting for pre-operative bariatric surgery evaluation. Comorbidities include type 2 diabetes, obstructive sleep apnea, and hypertension. Has completed 6-month medically supervised diet program. Psychological clearance obtained. Assessment: Morbid obesity, candidate for Roux-en-Y gastric bypass. Plan: Pre-op labs, cardiology clearance, nutritional counseling, surgery scheduled in 6 weeks.
```

---

## ENT (Ear, Nose, Throat)
**Expected:** `ent`

```
Patient is a 9-year-old male referred for recurrent tonsillitis — 7 episodes in the past 12 months, each requiring antibiotics. Parents report significant school absences. Tonsils are 3+ bilaterally with crypts. No peritonsillar abscess. Hearing within normal limits. Assessment: Recurrent tonsillitis meeting Paradise criteria. Plan: Tonsillectomy and adenoidectomy scheduled, pre-op bloodwork ordered, NPO instructions given.
```

```
58-year-old female with 3-year progressive bilateral hearing loss, worse on the right. Audiogram shows moderate sensorineural hearing loss bilaterally. No tinnitus or vertigo. MRI IAC negative for acoustic neuroma. Assessment: Age-related sensorineural hearing loss (presbycusis). Plan: Bilateral hearing aid fitting, audiology follow-up in 6 weeks.
```

---

## Hospice / Palliative Care
**Expected:** `hospice_palliative`

```
Patient is an 81-year-old male with end-stage COPD, FEV1 18% predicted, on home oxygen 4L continuously. Multiple hospitalizations in past 6 months. Patient and family have discussed goals of care. DNR/DNI order in place. Assessment: End-stage COPD, prognosis less than 6 months. Plan: Enroll in hospice, discontinue non-comfort medications, morphine 2.5mg q4h PRN dyspnea, lorazepam 0.5mg PRN anxiety, focus on comfort and quality of life.
```

---

## Letters
**Expected:** `letters`

```
To Whom It May Concern: I am writing on behalf of my patient, Mr. John Smith, a 48-year-old male under my care for moderate persistent asthma. Due to the nature of his condition, he requires daily use of his rescue inhaler and must avoid environments with significant dust, chemical fumes, or extreme cold. I respectfully request that his workplace accommodate these medical needs including assignment to a dust-free work area and permission to keep medication on his person at all times. Please feel free to contact my office with any questions.
```

---

## Office Notes
**Expected:** `office_notes`

```
Patient is a 38-year-old female presenting for follow-up of well-controlled hypothyroidism. Feeling well, no fatigue or cold intolerance. Current medication: levothyroxine 75mcg daily. Vitals stable, weight unchanged. TSH 1.8 mIU/L (normal). Physical exam unremarkable. Assessment: Hypothyroidism, well controlled. Plan: Continue current dose, repeat TSH in 12 months, return PRN.
```

---

## Ophthalmology
**Expected:** `ophthalmology`

```
Patient is a 72-year-old male presenting with gradually worsening vision in the right eye over 12 months. Best corrected visual acuity 20/80 OD, 20/25 OS. Slit lamp exam shows 3+ nuclear sclerotic cataract OD. IOP 14 bilaterally. Fundus normal. Assessment: Visually significant cataract, right eye. Plan: Phacoemulsification with IOL implantation scheduled, pre-op measurements completed, consent obtained.
```

---

## Pain Management
**Expected:** `pain_management`

```
Patient is a 50-year-old male with chronic low back pain secondary to lumbar degenerative disc disease, on opioid therapy for 2 years. Current medications: oxycodone 10mg TID. Urine drug screen positive for prescribed opioids only. Pain currently 5/10, baseline 8/10 without medication. Functional improvement noted — back to part-time work. Assessment: Chronic low back pain, stable on opioid therapy. Plan: Continue current regimen, PDMP reviewed, pill count performed, next appointment in 4 weeks, consider spinal cord stimulator evaluation.
```

---

## Pathology
**Expected:** `pathology`

```
SURGICAL PATHOLOGY REPORT. Specimen: Right breast core needle biopsy. Clinical history: 54-year-old female, 1.8cm spiculated mass on mammogram. Gross description: Multiple tan-white core fragments, 1.2cm aggregate. Microscopic description: Infiltrating ductal carcinoma, grade 2. ER positive (95%), PR positive (80%), HER2 negative (1+). Ki-67 index 18%. No lymphovascular invasion identified. Diagnosis: Invasive ductal carcinoma, right breast, hormone receptor positive, HER2 negative.
```

---

## Podiatry
**Expected:** `podiatry`

```
Patient is a 61-year-old male with type 2 diabetes presenting for routine diabetic foot exam. Monofilament testing shows loss of protective sensation bilaterally. Pedal pulses 2+ bilaterally. ABI 1.0. Skin intact, no ulcerations. Toenails thickened with onychomycosis of bilateral great toes. Assessment: Diabetic peripheral neuropathy, onychomycosis. Plan: Nail debridement performed, oral terbinafine 250mg daily x12 weeks, custom molded orthotics ordered, footwear assessment, return in 3 months.
```

---

## Deliberately Tricky Inputs
Use these to stress test the model — notes that overlap multiple specialties.

```
Patient is an 8-year-old with type 1 diabetes presenting for quarterly follow-up. HbA1c 7.9%. Insulin pump settings reviewed. No hypoglycemic episodes. Growth and development on track. Assessment: T1DM, well controlled. Plan: continue current insulin regimen, CGM sensor refill, nutritionist visit.
```
*(Could be: pediatrics OR endocrinology)*

```
Post-op day 2 following laparoscopic appendectomy. Patient tolerating clear liquids, bowel sounds present, incision sites clean and dry. Pain controlled on oral acetaminophen. WBC normalizing at 9.2. Assessment: Uncomplicated post-appendectomy recovery. Plan: advance diet, discharge home tomorrow, follow up in 2 weeks.
```
*(Could be: surgery OR gastroenterology)*

```
Patient is a 70-year-old female with known COPD presenting with worsening dyspnea, increased sputum production, and fever. CXR shows right lower lobe infiltrate. SpO2 88% on room air. Assessment: COPD exacerbation with community-acquired pneumonia. Plan: azithromycin, prednisone, albuterol nebs, supplemental O2, admit for observation.
```
*(Could be: cardiovascular_pulmonary OR emergency)*

---

## How to interpret results

| Confidence | Meaning |
|------------|---------|
| >85% | Model is confident — strong prediction |
| 60–85% | Reasonable prediction — note may overlap specialties |
| <60% | Model is uncertain — note is ambiguous or rare specialty |

A correct top-1 prediction = model working. A correct top-3 prediction = acceptable for production use.


Cell 1 — Install & upload app.py


!pip install -q fastapi uvicorn pyngrok nest-asyncio
Upload app.py to /content/ via the Colab file panel (or drag-and-drop).

Cell 2 — Start the server


import nest_asyncio, uvicorn, threading
from pyngrok import ngrok

nest_asyncio.apply()
ngrok.set_auth_token("3E2x9Lzrgcmd090KtUHJIKPGVUK_2ChwcS6iaAV7hSe3J6D4K")
public_url = ngrok.connect(8000)
print("Open:", public_url)

threading.Thread(
    target=uvicorn.run,
    kwargs={"app": "app:app", "host": "0.0.0.0", "port": 8000},
    daemon=True
).start()
Make sure Drive is mounted first (the model loads from MyDrive/CPT_ICD_Engine/models/specialty_model). The printed URL is your public web app link.