import { BrowserRouter, Route, Routes } from 'react-router-dom';
import Layout from './components/Layout';
import { OptimizationProvider } from './context/OptimizationContext';
import CloudAdvisorPage from './pages/CloudAdvisorPage';
import ForecastDetailsPage from './pages/ForecastDetailsPage';
import ForecastPage from './pages/ForecastPage';
import OptimizePage from './pages/OptimizePage';
import ResultsPage from './pages/ResultsPage';
import WhatIfPage from './pages/WhatIfPage';

export default function App() {
  return (
    <BrowserRouter>
      <OptimizationProvider>
        <Layout>
          <Routes>
            <Route path="/" element={<OptimizePage />} />
            <Route path="/forecast" element={<ForecastPage />} />
            <Route path="/forecast/details" element={<ForecastDetailsPage />} />
            <Route path="/results" element={<ResultsPage />} />
            <Route path="/what-if" element={<WhatIfPage />} />
            <Route path="/cloud-advisor" element={<CloudAdvisorPage />} />
          </Routes>
        </Layout>
      </OptimizationProvider>
    </BrowserRouter>
  );
}
