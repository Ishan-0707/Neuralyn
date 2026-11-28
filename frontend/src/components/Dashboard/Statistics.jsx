export default function Statistics({ analytics }) {
  const values = [
    ['Saved conversations', analytics?.total_conversations ?? '—'],
    ['Average pipeline time', analytics?.average_pipeline_time == null ? '—' : `${analytics.average_pipeline_time}s`],
    ['Supported claims', analytics?.total_supported_claims ?? '—'],
    ['Uncertain claims', analytics?.total_uncertain_claims ?? '—'],
  ];
  return <div className="statistics-grid">{values.map(([label, value]) => <div className="stat-block" key={label}><span>{label}</span><strong>{value}</strong></div>)}</div>;
}