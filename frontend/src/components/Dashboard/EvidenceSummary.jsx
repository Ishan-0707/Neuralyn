export default function EvidenceSummary({ analytics }) {
  const claims = analytics?.total_supported_claims || 0;
  const uncertain = analytics?.total_uncertain_claims || 0;
  return <div className="evidence-summary" aria-label="Evidence review totals">
    <div><strong>{claims}</strong><span>supported findings</span></div>
    <div><strong>{uncertain}</strong><span>uncertain findings</span></div>
    <p>These counts reflect model judgments against retrieved sources, not measured accuracy.</p>
  </div>;
}