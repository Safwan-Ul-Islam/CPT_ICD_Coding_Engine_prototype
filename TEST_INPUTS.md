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
**Expected:** `endocrinology`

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
