from pathlib import Path
import csv
import json

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_CSV = PROJECT_DIR / "results" / "paraphrases_to_review.csv"
OUTPUT_JSONL = PROJECT_DIR / "data" / "queries_paraphrases.jsonl"

# AI-assisted paraphrase candidates approved by the user.
# These are not independent expert validations; audit scientific meaning before publication.
PARAPHRASES = {
    "1014": "Rapamycin lowers triacylglycerol levels in fruit flies.",
    "1021": "Higher basal expression and rapid activation of interferon-induced genes decrease the survival of granule neurons infected with West Nile virus.",
    "1041": "Replacing histone H2A with H2A.Z delays gene activation in yeast by stabilizing +1 nucleosomes.",
    "1089": "Smc5/6 engagement activates the SUMO E3 ligase Mms21 through ATP-dependent remodeling.",
    "1104": "Stroke patients previously treated with direct oral anticoagulants have a lower in-hospital mortality risk than those previously treated with warfarin.",
    "1110": "Inadequate nutrition does not predict the development of chronic diseases.",
    "1130": "During active inflammation, αvβ8-deficient regulatory T cells are better at suppressing pathogenic T-cell responses.",
    "1132": "TCR/CD3 microdomains are essential for immunologic synapse formation and T-cell activation.",
    "1144": "Taxes on sugar-sweetened drinks did not change the incidence of type II diabetes in India.",
    "1146": "Teaching hospitals do not deliver better-quality care than non-teaching hospitals.",
    "1197": "Having access to safe study spaces does not reduce homelessness.",
    "1199": "The benefits of colchicine occurred alongside effective, widespread secondary prevention measures, including high-dose statins.",
    "127": "Arginine at position 90 in p150n plays an important role in its interaction with EB1.",
    "1319": "Transplanted human glial cells are capable of differentiating within the host organism.",
    "1337": "The UBC13 ubiquitin ligase forms a K63-linked polyubiquitin chain at PCNA K164.",
    "1352": "Infection with West Nile virus leads to increased mosGCTL-1 expression.",
    "1379": "Women who had a higher birth weight have an increased likelihood of developing breast cancer later in life.",
    "143": "Autologous mesenchymal stem cell transplantation leads to fewer opportunistic infections than induction therapy using anti-interleukin-2 receptor antibodies.",
    "198": "CCL19 is not present in draining lymph nodes (dLNs).",
    "213": "CRP levels do not predict postoperative mortality after coronary artery bypass graft surgery.",
    "216": "CX3CR1 expression on Th2 cells negatively affects T-cell survival.",
    "248": "Chenodeoxycholic acid treatment leads to increased whole-body energy expenditure.",
    "268": "Exposure to cold increases the recruitment of brown adipose tissue (BAT).",
    "275": "Using PI3K and MEK 1/2 inhibitors together is effective against KRAS-mutant tumors.",
    "327": "Removing αvβ8 does not cause spontaneous inflammation.",
    "350": "Translation initiation factor IF3 determines the distinction between initiator and elongator tRNAs.",
    "354": "Reduced expression and abnormal localization of Scribble prevent cell transformation and mammary tumor formation.",
    "362": "During the early primary antibody response, activated B cells migrate toward inner and outer paracortical regions where stromal cells generate oxysterol accumulation.",
    "42": "A high microerythrocyte count increases susceptibility to severe anemia in individuals with homozygous alpha-thalassemia trait.",
    "436": "Free histones are broken down through a Rad53-dependent process after DNA replication is complete.",
    "440": "Fz/PCP-dependent Pk is positioned at the anterior membrane of notochord cells during zebrafish neurulation.",
    "49": "ADAR1 interacts with Dicer to cleave precursor microRNA (pre-miRNA).",
    "51": "ALDH1 expression is linked to more favorable outcomes in breast cancer patients.",
    "514": "High dietary calcium intake is not required to prevent secondary hyperparathyroidism in people with 25(OH)D levels above 75 nmol/liter.",
    "527": "Removing the Sbds gene from osterix-expressing mesenchymal stem and progenitor cells in mice prevents oxidative stress.",
    "532": "Elevated blood fibrinogen levels reduce thrombosis rates in femoropopliteal bypass grafts.",
    "535": "Hypertension is commonly found in individuals with type 1 diabetes.",
    "551": "ITAM phosphorylation blocks TCR signal transmission from the echo-domain to the receptor's cytoplasmic tail.",
    "693": "Leukocyte reduction in blood products decreases infectious complications associated with red blood cell transfusions.",
    "716": "Reduced miR7a expression plays a biological role in the testis.",
    "728": "Ly6C high monocytes have weaker inflammatory activity than Ly6C low monocytes.",
    "768": "Thiopurine methyltransferase (TPMT) converts mercaptopurine into inactive methylmercaptopurine.",
    "770": "In elderly patients with metastatic colorectal cancer, single-agent fluoropyrimidine treatment provides lower efficacy and poorer quality of life than oxaliplatin-based chemotherapy.",
    "811": "Mice without SVCT2 show substantially elevated ascorbic acid levels in both the brain and adrenal glands.",
    "832": "NFAT4 activation depends on calcium mobilization mediated by IP3 receptors.",
    "903": "Activating PD-1 on monocytes decreases their IL-10 production.",
    "922": "Individuals in stable partnerships experience faster progression from HIV infection to AIDS.",
    "94": "Albendazole is a treatment for lymphatic filariasis.",
    "982": "Proteins produced at the growth cone undergo ubiquitination more frequently than proteins in the cell body.",
}

def main():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_CSV}\n"
            "Run this script from the project folder and make sure "
            "results/paraphrases_to_review.csv exists."
        )

    with INPUT_CSV.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    available = {
        str(row.get("query_id", "")).strip(): row
        for row in rows
        if str(row.get("query_id", "")).strip()
    }

    missing = sorted(set(PARAPHRASES) - set(available))
    if missing:
        raise ValueError(f"These query IDs are missing from the review CSV: {missing}")

    OUTPUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    with OUTPUT_JSONL.open("w", encoding="utf-8") as f:
        for query_id, paraphrase in PARAPHRASES.items():
            if query_id == "1270":
                continue
            original = str(available[query_id].get("original_query", "")).strip()
            if not original:
                raise ValueError(f"Original query is empty for query_id={query_id}")

            record = {
                "query_id": query_id,
                "original_query": original,
                "paraphrase": paraphrase,
                "verified": True,
                "reviewed": True,
                "reviewed_by": "user",
                "ai_assisted": True,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    print("=" * 55)
    print("PARAPHRASE FILE CREATED")
    print("=" * 55)
    print(f"Records: {count}")
    print("Excluded: query_id 1270")
    print(f"Saved to: {OUTPUT_JSONL}")

if __name__ == "__main__":
    main()
