# Deployment

Three different states; do not mix them:

| State | Meaning | Status in this repo |
| --- | --- | --- |
| Local preview | `streamlit run app.py` on your machine | Verified (see QA log) |
| Public deployment | Hosted URL anyone can open | Not done; needs owner action |
| Custom domain | Your own hostname | Out of scope |

## Option A - local preview (verified path)

```bash
pip install -r requirements.txt
python scripts/train_evaluate.py
python -m streamlit run app.py
```

Open the printed local URL. No secrets, no API keys, no GPU. Tested on
Python 3.13.18; any maintained 3.11+ runtime should work.

## Option B - Streamlit Community Cloud (deploy-ready, not deployed)

Public hosting was not performed (needs the owner's account) and is not
claimed. To deploy it yourself in a browser:

1. Push this folder to a GitHub repo you own (do not commit secrets; there
   are none).
2. Sign in at share.streamlit.io with your own GitHub account.
3. Create app > pick the repo/branch > main file `app.py` (repo root).
4. Advanced settings: pick a supported Python 3.11+ runtime per the current
   Streamlit docs; no secrets needed.
5. Deploy, then open the public URL in a private window before sharing it.

Current-host limits (check docs.streamlit.io at deploy time; they change):
Community Cloud apps sleep after inactivity, share limited CPU/RAM, and offer
no GPU and no persistent disk beyond the repo. This app fits easily: ~1 MB
data, ~0.6 MB model bundle, CPU-only inference over precomputed scores.

Never send passwords, OTPs, or tokens to anyone; deployment happens in your
own account only.

## Power BI

No PBIX is built or embedded. The extension path is documented in
`docs/POWERBI_EXTENSION.md` (scored CSV + DAX + build steps). If you publish
a dashboard to the web, keep it to this fictional data; never publish real
customer data via Publish to web.

## After any deploy

- Confirm the public URL loads cold (after sleep) and warm.
- Walk Overview > Score explorer > Evaluation > Error analysis once.
- Record the real URL and date in the QA log; until then, no public URL exists.
