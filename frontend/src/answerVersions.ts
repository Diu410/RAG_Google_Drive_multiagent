import type { Message } from "./chatTypes";

type Version = { text: string; labels: string[] };
export type AnswerVersionGroup = { key: string; versions: Version[] };

function comparisonKey(text: string): string {
  const trimmed = text.trim();
  // Quotes in code/formulas can be meaningful: only collapse plain prose.
  if (/[`$]|~~~|\\[([]/.test(trimmed)) return trimmed;
  return trimmed.replace(/[«»“”„]/g, '"');
}

/** Presentation only: never rewrite stored versions or infer semantic equality. */
export function groupAnswerVersions(steps: Message["steps"]): AnswerVersionGroup[] {
  const candidates = [
    { label: "Черновик", text: steps?.draft },
    { label: "После редактуры", text: steps?.edited },
    ...(steps?.enhanced || []).map((text, index) => ({
      label: `Дополнительная версия ${index + 1}`, text,
    })),
  ];
  const groups: AnswerVersionGroup[] = [];
  for (const { label, text } of candidates) {
    if (typeof text !== "string" || !text.trim()) continue;
    const key = comparisonKey(text);
    const group = groups.find(item => item.key === key);
    if (!group) {
      groups.push({ key, versions: [{ text, labels: [label] }] });
      continue;
    }
    const identical = group.versions.find(version => version.text.trim() === text.trim());
    if (identical) identical.labels.push(label);
    else group.versions.push({ text, labels: [label] });
  }
  return groups;
}
