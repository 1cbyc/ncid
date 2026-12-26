export interface ExtractedEntities {
  amounts: Array<{ text: string; amount_ngn: number }>;
  quantities: Array<{ text: string; value: number | string; unit: string }>;
  locations: string[];
  payment_channels: string[];
  order_refs: string[];
  variants: string[];
}

const NIGERIAN_LOCATIONS = [
  "Lekki Phase 1", "Victoria Island", "Lagos Island", "Port Harcourt",
  "Wuse 2", "Lekki", "Ajah", "Ikeja", "Yaba", "Surulere", "Ikoyi", "Festac",
  "Wuse", "Garki", "Maitama", "Gwarinpa", "Abuja", "Lagos", "Ibadan", "Kano",
  "Enugu", "Onitsha", "Benin", "Aba", "Uyo", "Calabar", "Kaduna", "Warri",
  "Owerri", "Abeokuta", "Asaba", "Jos", "Ilorin", "Akure", "Ogun", "Rivers",
  "Anambra", "VI", "PH",
];

const PAYMENT_CHANNELS = [
  "pay on delivery", "payment on delivery", "bank account", "account number",
  "ATM card", "OPay", "PalmPay", "Kuda", "Moniepoint", "GTBank", "Access Bank",
  "Zenith", "UBA", "FirstBank", "POS", "transfer", "aza", "POD", "deposit",
  "store credit", "cash refund",
];

const WORD_NUMBERS: Record<string, number> = {
  one: 1, two: 2, three: 3, four: 4, five: 5, six: 6,
  seven: 7, eight: 8, nine: 9, ten: 10, twenty: 20, half: 0.5,
};

const AMOUNT_RE =
  /(?:₦|ngn\s*|naira\s*)(\d[\d,]*(?:\.\d+)?)\s*(k|m)?\b|\b(\d+(?:\.\d+)?)\s*(k)\b|\b(\d[\d,]*)\s*(?:naira)\b/gi;
const QUANTITY_RE =
  /\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|twenty|half)\s+(pieces?|pcs|cartons?|packs?|bags?|bottles?|boxes?|dozens?|yards?|kegs?|jars?|pairs?|sets?|bundles?)\b/gi;
const ORDER_REF_RE = /\b(?:order\s*#?\s*|#)(\d{3,10})\b/gi;
const VARIANT_RE =
  /\b(?:size\s+\d{1,2}|xx?l|xl|medium|small|large|\d+(?:gb|tb|kg|l|ml|mah|w|watts?)|\d+-inch)\b/gi;

function escapeRegex(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export function extractEntities(text: string): ExtractedEntities {
  const amounts: Array<{ text: string; amount_ngn: number }> = [];
  for (const m of text.matchAll(AMOUNT_RE)) {
    let val = 0;
    if (m[1]) {
      const num = parseFloat(m[1].replaceAll(",", ""));
      const unit = (m[2] ?? "").toLowerCase();
      val = num * (unit === "k" ? 1000 : unit === "m" ? 1_000_000 : 1);
    } else if (m[3]) {
      val = parseFloat(m[3]) * 1000;
    } else if (m[5]) {
      val = parseFloat(m[5].replaceAll(",", ""));
    }
    amounts.push({ text: m[0].trim(), amount_ngn: Number.isInteger(val) ? val : Math.round(val * 100) / 100 });
  }

  const quantities: Array<{ text: string; value: number | string; unit: string }> = [];
  for (const m of text.matchAll(QUANTITY_RE)) {
    const rawNum = m[1].toLowerCase();
    const val = WORD_NUMBERS[rawNum] ?? (/^\d+$/.test(rawNum) ? parseInt(rawNum, 10) : rawNum);
    quantities.push({ text: m[0], value: val, unit: m[2].toLowerCase() });
  }

  const locations: string[] = [];
  const seenLoc = new Set<string>();
  for (const loc of NIGERIAN_LOCATIONS) {
    const flags = loc === "VI" || loc === "PH" ? "" : "i";
    if (new RegExp(`\\b${escapeRegex(loc)}\\b`, flags).test(text)) {
      const key = loc.toLowerCase();
      if (!seenLoc.has(key) && ![...seenLoc].some((existing) => existing.includes(key))) {
        seenLoc.add(key);
        locations.push(loc);
      }
    }
  }

  const paymentChannels: string[] = [];
  const seenPay = new Set<string>();
  for (const ch of PAYMENT_CHANNELS) {
    const flags = ch === "POS" || ch === "UBA" || ch === "POD" ? "" : "i";
    if (new RegExp(`\\b${escapeRegex(ch)}\\b`, flags).test(text)) {
      const key = ch.toLowerCase();
      if (!seenPay.has(key)) {
        seenPay.add(key);
        paymentChannels.push(ch);
      }
    }
  }

  const orderRefs = [...text.matchAll(ORDER_REF_RE)].map((m) => m[0]);
  const variants = [...new Set([...text.matchAll(VARIANT_RE)].map((m) => m[0]))].sort();

  return {
    amounts,
    quantities,
    locations,
    payment_channels: paymentChannels,
    order_refs: orderRefs,
    variants,
  };
}
