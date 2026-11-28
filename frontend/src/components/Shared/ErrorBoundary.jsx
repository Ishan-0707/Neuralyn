import { Component } from 'react';

export default class ErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { failed: false };
  }

  static getDerivedStateFromError() {
    return { failed: true };
  }

  render() {
    if (this.state.failed) {
      return <main className="fatal-state"><p className="eyebrow">APPLICATION ERROR</p><h1>Neuralyn could not render this view.</h1><p>Reload the page to try again.</p></main>;
    }
    return this.props.children;
  }
}