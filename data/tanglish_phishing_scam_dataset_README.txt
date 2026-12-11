Tanglish Phishing / Scam Message Dataset
=========================================

Files
-----
- tanglish_phishing_scam_dataset.csv: 754 labeled Tanglish examples (696 after removing
  54 exact duplicates and 4 translated benign messages; see ../README.md and
  audit_decisions.csv).
- tanglish_ham_translations.csv: 4,827 benign Tanglish messages (translations of the
  UCI ham messages; see ../README.md).
- This README explains scope and provenance.

Schema
------
id, message, label, scam_category, red_flags, provenance

Label
-----
All records are labeled SCAM (rows TX666-TX754 use lower-case "scam"; the scripts
normalise the label to upper case). This is a positive-only starter set, not a balanced
classification dataset on its own. For benign messages, use tanglish_ham_translations.csv,
and test each translation only with a model that never saw its English original (see
../src/benign_experiments.py).

Provenance and limitations
--------------------------
None of the messages is an intercepted SMS received by an identified person. The
messages were collected from public web pages and GitHub repositories (groups A, B, D)
or translated from the UCI SMS Spam Collection (group C), and the authors rendered them
in Tanglish by hand. Generative AI was not used to write the scam messages. Most rows in
groups A and D are labelled in the provenance field as synthetic examples or
adaptations of documented patterns, and group B adapts a repository whose own data is
synthetic. Where public reporting supports a pattern, the source URL is listed in the
row's provenance field.

The sources below were identified after collection. The dataset does not record which
source each message came from.

Public references consulted
---------------------------
1. Government of India / Press Information Bureau, DoT action on electricity KYC
   update scams (17 June 2024):
   https://www.pib.gov.in/Pressreleaseshare.aspx?PRID=2025970&lang=2&reg=48
2. Tamil Nadu electricity bill scam reporting:
   https://www.news9live.com/state/tamil-nadu/electricity-bill-scam-on-the-rise-in-tamil-nadu-60-complaints-in-two-months-190449
3. Tamil Nadu courier / USSD call-forwarding scam warning:
   https://www.dtnext.in/news/tamilnadu/ussd-dial-the-emerging-cyber-fraud-warn-tn-cybercrime-cops
4. West Bengal Cyber Crime Wing, fake job offer SMS:
   https://cybercrimewing.wb.gov.in/FakeJobOfferSMS
5. Puducherry Police, Internet Safety User Handbook (parcel-delivery scam):
   https://police.py.gov.in/Internet%20Safety%20-%20User%20Safety%20Handbook.pdf
6. National Cyber Crime Reporting Portal advisories:
   https://cybercrime.gov.in/Webform/Advisory.aspx
7. ScamShield-AI repository (group B):
   https://github.com/mahalakshmidrv/ScamShield-AI/blob/main/data/processed/scam_dataset.csv
8. Indian Cyber Crime Coordination Centre (I4C), MHA, "Fake SMSs related to unpaid
   Electricity Bill to dupe citizens", Cyber Crime Information-156 (10 May 2022):
   https://cybercrime.gov.in/assets/learning-corner/advisory/pdf/Fake%20SMSs%20related%20to%20unpaid.pdf
9. Zscaler ThreatLabz, "SMS scams trick Indian banking customers into installing
   malicious apps" (December 2022):
   https://www.zscaler.com/blogs/security-research/sms-scams-trick-indian-banking-customers-installing-malicious-apps
10. Moneylife, "Fraud alert: beware of these 5 SMS/calls" (3 December 2022):
   https://www.moneylife.in/article/fraud-alert-beware-of-these-5-sms-calls/69076.html
11. Times of India, "There is a new scam around Paytm KYC that you need to be careful
   about" (updated 14 September 2020):
   https://timesofindia.indiatimes.com/gadgets-news/there-is-a-new-scam-around-paytm-kyc-that-you-need-to-be-careful-about/articleshow/78086132.cms
12. HumainOne, fake bank KYC SMS scam alert:
   https://humainone.in/scam-alerts/fake-bank-kyc-sms/
13. Go2ScamFinder, Tamil guide to fake bank and KYC messages:
   https://go2scamfinder.com/guides/ta/bank-kyc-sms-scam.html
14. UCI SMS Spam Collection (group C and the benign translations), from public copies:
   https://archive.ics.uci.edu/dataset/228/sms+spam+collection
   https://github.com/abdelrahmaan/NLP-with-Python-for-Machine-Learning-Essential-Training/blob/master/spam.csv
   https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset

Safety
------
Links, phone numbers, and app files are represented with placeholders. Do not replace
placeholders with live malicious links or use this dataset to contact real people.
For actual incidents in India, report financial cyber fraud promptly via 1930 or
https://cybercrime.gov.in/.
