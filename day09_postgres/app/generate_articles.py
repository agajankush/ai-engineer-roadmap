"""Day 09 - Generate a ~1,000-row synthetic TrailPeak help-centre CSV.

Keeps the 30 hand-written articles (KB-001..KB-030) and adds generated ones built from
product x topic templates, so nearest-neighbour search has a realistic amount of data.
Deterministic: the same --seed always produces the same file.

    uv run python day09_postgres/app/generate_articles.py
    uv run python day09_postgres/app/generate_articles.py --n 1000 --seed 42
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

DAY09_DIR = Path(__file__).resolve().parents[1]
SOURCE_CSV = DAY09_DIR / "data" / "trailpeak_help_center.csv"
DEFAULT_OUT = DAY09_DIR / "data" / "trailpeak_help_center_1000.csv"
FIELDS = ["doc_id", "category", "title", "content"]

PRODUCTS = [
    "hiking boots", "trail runners", "rain jacket", "insulated down jacket", "fleece midlayer",
    "softshell pants", "2-person tent", "ultralight tent", "sleeping bag", "sleeping pad",
    "40L backpack", "daypack", "trekking poles", "headlamp", "camp stove", "water filter",
    "merino base layer", "hiking socks", "gaiters", "climbing harness", "bike helmet",
    "ski goggles", "insulated water bottle", "camp chair", "hammock",
]  # fmt: skip

# (title template, content template) per category. {p} = product; {a}..{d} = detail fragments.
TOPICS: dict[str, list[tuple[str, str]]] = {
    "Shipping": [
        ("Shipping times for {p}",
         "Orders containing {p} usually ship within {a}. {b} Tracking is emailed once the "
         "parcel leaves our warehouse."),
        ("International delivery of {p}",
         "We ship {p} to {c}. Duties and import taxes are {d} and shown at checkout. "
         "Delivery normally takes {a} after dispatch."),
        ("Expedited shipping for {p}",
         "Need your {p} fast? Express delivery is available to {c} for orders placed before "
         "2 pm. {b}"),
        ("{p} arrived damaged in transit",
         "If your {p} arrived damaged, photograph the item and the box and contact us within "
         "{a}. We send a replacement at no cost. {b}"),
        ("Lost or delayed parcel with {p}",
         "If tracking for your {p} has not updated in {a}, we open a claim with the carrier "
         "and reship or refund once it is confirmed lost."),
    ],
    "Returns": [
        ("Returning unworn {p}",
         "Unused {p} can be returned within {a} of delivery for a full refund. Keep the tags "
         "attached and use the prepaid label from your account. {b}"),
        ("Returning {p} after use outdoors",
         "Used {p} qualify for our Trail Promise: return them within {a} even after a trip "
         "outdoors and we issue store credit. {b}"),
        ("Exchanging {p} for another size",
         "Exchanges for {p} are free. Start the exchange in your account, ship the original "
         "back and we send the new size as soon as the return is scanned."),
        ("Refund timing for returned {p}",
         "Refunds for returned {p} are issued within {a} of the item reaching our warehouse "
         "and appear on your card in 3-5 business days. {b}"),
        ("Returning {p} bought as a gift",
         "Gift recipients can return {p} with the gift receipt for store credit. The buyer is "
         "not notified. {b}"),
    ],
    "Warranty": [
        ("{p} warranty coverage",
         "Our {p} carry a {d} warranty against manufacturing defects such as failed seams, "
         "zips or buckles. Normal wear and accidental damage are not covered."),
        ("Filing a warranty claim for {p}",
         "To claim on {p}, submit photos and your order number through the warranty form. "
         "Claims are reviewed within {a}. {b}"),
        ("Zip or buckle failure on {p}",
         "A broken zip or buckle on {p} is a common warranty repair. We fix it free within "
         "the warranty period, usually in {a}."),
        ("Repair service for out-of-warranty {p}",
         "Outside warranty, our repair workshop can fix {p} for a flat fee. Turnaround is "
         "about {a}. {b}"),
        ("Is wear and tear on {p} covered?",
         "Abrasion, fading and worn soles on {p} are normal wear and are not covered by the "
         "warranty, but our repair service can help extend their life."),
    ],
    "Sizing": [
        ("Size guide for {p}",
         "Our {p} run {e}. Measure yourself in the evening and compare with the size chart "
         "on the product page. {b}"),
        ("Choosing between two sizes of {p}",
         "If you are between sizes for {p}, size up when you plan to layer underneath or "
         "wear thicker socks, and size down for a close, technical fit."),
        ("Women's and men's fit of {p}",
         "Women's {p} are cut narrower at the shoulders and hips. Many customers choose by "
         "fit rather than label; see the size chart for exact measurements."),
        ("Kids' sizing for {p}",
         "Kids' {p} come in sizes for ages 4-14. Growing room of about one size is fine for "
         "most kids. {b}"),
        ("Fit check for {p} before a long trip",
         "Wear your new {p} around the house for a few days before a long trip. If the fit "
         "is wrong you can still return them unused within {a}."),
    ],
    "Product Care": [
        ("Cleaning your {p}",
         "Clean {p} with lukewarm water and a mild, non-detergent soap. {b} Let them air dry "
         "away from direct heat."),
        ("Storing {p} between seasons",
         "Store {p} clean and fully dry in a cool, ventilated place. Avoid compressing them "
         "for months at a time and keep them out of direct sunlight."),
        ("Waterproofing and reproofing {p}",
         "Over time the water repellency of {p} fades. Wash them, then apply a spray-on DWR "
         "treatment and tumble dry on low if the label allows."),
        ("Drying {p} after a wet trip",
         "After a wet trip, open up your {p} and let them dry at room temperature. Never put "
         "them next to a fire or radiator, which can damage glues and fabrics."),
        ("Removing odours from {p}",
         "Odours in {p} come from bacteria. Wash with a technical cleaner, add a cup of "
         "white vinegar to the rinse and dry completely before storing."),
    ],
    "Orders": [
        ("Changing an order with {p}",
         "You can change the size or colour of {p} within {f} of placing the order from "
         "your account page. After that the order is already being packed."),
        ("Cancelling an order for {p}",
         "Orders for {p} can be cancelled within {f}. Once shipped, cancel by returning the "
         "parcel unopened for a full refund."),
        ("{p} out of stock",
         "When {p} are out of stock, click 'Notify me' on the product page. Restocks usually "
         "arrive in {a}. {b}"),
        ("Pre-ordering new {p}",
         "Pre-orders for new {p} are charged when they ship, not when you order. You can "
         "cancel a pre-order at any time before dispatch."),
        ("Price match on {p}",
         "If you find {p} cheaper at an authorised retailer within {a} of purchase, we "
         "refund the difference. Send us a link to the offer."),
    ],
    "Membership": [
        ("Member discount on {p}",
         "TrailPeak members get 10% off {p} and earn points on every purchase. The discount "
         "is applied automatically when you are logged in."),
        ("Earning points on {p}",
         "Every purchase of {p} earns 1 point per dollar. Points convert to rewards at 500 "
         "points and expire after {d} of account inactivity."),
        ("Member early access to {p}",
         "Members get early access to new {p} releases and sale events, usually {a} before "
         "the public. Watch your inbox for the invite."),
        ("Using rewards on {p}",
         "Apply member rewards to {p} at checkout. Rewards cannot be combined with other "
         "coupon codes but do stack with sale prices."),
        ("Member free shipping for {p}",
         "Members get free standard shipping on {p} with no minimum order. {b}"),
    ],
    "Stores": [
        ("Trying {p} in store",
         "Most TrailPeak stores stock {p} for you to try on. Check live store stock on the "
         "product page before you visit. {b}"),
        ("Buy online, pick up {p} in store",
         "Choose click-and-collect at checkout to pick up {p} from a store, usually ready in "
         "{a}. Bring your order confirmation and photo ID."),
        ("Returning online {p} to a store",
         "Online orders of {p} can be returned at any TrailPeak store. The refund goes back "
         "to your original payment method. {b}"),
        ("In-store fitting service for {p}",
         "Staff in our stores offer a free fitting session for {p}. Booking is recommended "
         "on weekends; walk-ins are welcome on weekdays."),
        ("Renting {p} from a store",
         "Selected stores rent {p} by the day or week. Rental fees can be put toward buying "
         "the same item within {a}."),
    ],
}  # fmt: skip

DETAILS: dict[str, list[str]] = {
    "a": ["24 hours", "2 business days", "3-5 business days", "7 days", "14 days", "30 days",
          "60 days"],
    "b": ["Contact support if you have questions.", "Members get this free.",
          "Sale items follow the same policy.", "This applies to orders from our website and "
          "app.", "Bulky items may take one extra day.", "We email you at every step."],
    "c": ["Canada", "the UK and EU", "Australia and New Zealand", "Japan", "most US states",
          "Mexico"],
    "d": ["2-year", "3-year", "5-year", "lifetime", "12-month"],
    "e": ["true to size", "slightly small", "slightly large", "narrow", "wide"],
    "f": ["30 minutes", "1 hour", "2 hours"],
}  # fmt: skip


def load_originals(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return [{k: row[k] for k in FIELDS} for row in csv.DictReader(f)]


def generate(n_total: int, seed: int, originals: list[dict[str, str]]) -> list[dict[str, str]]:
    rng = random.Random(seed)
    combos = [(cat, i, p) for cat, topics in TOPICS.items() for i in range(len(topics))
              for p in PRODUCTS]  # fmt: skip
    needed = n_total - len(originals)
    if needed < 0 or needed > len(combos):
        raise ValueError(f"--n must be between {len(originals)} and {len(originals) + len(combos)}")
    rng.shuffle(combos)

    rows = list(originals)
    for number, (category, topic_idx, product) in enumerate(combos[:needed], start=len(rows) + 1):
        title_tpl, content_tpl = TOPICS[category][topic_idx]
        fill = {key: rng.choice(options) for key, options in DETAILS.items()}
        title = title_tpl.format(p=product, **fill)
        rows.append({
            "doc_id": f"KB-{number:03d}",
            "category": category,
            "title": title[0].upper() + title[1:],
            "content": content_tpl.format(p=product, **fill),
        })  # fmt: skip
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a synthetic help-centre CSV.")
    parser.add_argument("--n", type=int, default=1000, help="Total rows, including originals.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        originals = load_originals(SOURCE_CSV)
        rows = generate(args.n, args.seed, originals)
    except (OSError, KeyError, ValueError) as exc:
        print(f"Could not generate articles: {exc}", file=sys.stderr)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} articles ({len(originals)} original) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
