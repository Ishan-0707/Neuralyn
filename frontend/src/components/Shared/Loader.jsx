export default function Loader({ label = 'Loading' }) {
  return <div className="inline-loader" role="status"><span className="loader-mark" />{label}</div>;
}