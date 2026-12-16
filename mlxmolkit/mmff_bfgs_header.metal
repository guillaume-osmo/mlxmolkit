
// ---- Constants ----
constant float TOLX = 1.2e-6f;
constant float FUNCTOL = 1e-4f;
constant float MOVETOL = 1e-6f;
constant float EPS_GUARD = 3e-7f;
constant float MAX_STEP_FACTOR = 100.0f;
constant int MAX_LS_ITERS = 1000;
constant float GRAD_SCALE_INIT = 0.1f;
constant float GRAD_CAP = 10.0f;
constant float DEG_TO_RAD = 3.14159265358979323846f / 180.0f;
constant float RAD_TO_DEG = 180.0f / 3.14159265358979323846f;

// ---- Bond stretch energy for one pair ----
inline float bond_stretch_e(
    const device float* pos, int i1, int i2, float kb, float r0
) {
    float dx = pos[i1*3+0] - pos[i2*3+0];
    float dy = pos[i1*3+1] - pos[i2*3+1];
    float dz = pos[i1*3+2] - pos[i2*3+2];
    float d = sqrt(dx*dx + dy*dy + dz*dz);
    float dr = d - r0;
    float dr2 = dr * dr;
    // cs = -2, cs2 = 7/3
    return (143.9325f / 2.0f) * kb * dr2 * (1.0f - 2.0f * dr + (7.0f/3.0f) * dr2);
}

// ---- Bond stretch gradient for one pair ----
inline void bond_stretch_g(
    const device float* pos, device float* grad,
    int i1, int i2, float kb, float r0
) {
    float dx = pos[i1*3+0] - pos[i2*3+0];
    float dy = pos[i1*3+1] - pos[i2*3+1];
    float dz = pos[i1*3+2] - pos[i2*3+2];
    float d2 = dx*dx + dy*dy + dz*dz;
    float d = sqrt(max(d2, 1e-16f));
    float inv_d = (d > 1e-8f) ? 1.0f / d : 0.0f;
    float dr = d - r0;
    // dE/dr = 143.9325 * kb * dr * (1 - 3*dr + 14/3*dr^2)
    float de_dr = 143.9325f * kb * dr * (1.0f - 3.0f * dr + (14.0f/3.0f) * dr * dr);
    float f = de_dr * inv_d;
    float gx = f * dx, gy = f * dy, gz = f * dz;
    grad[i1*3+0] += gx; grad[i1*3+1] += gy; grad[i1*3+2] += gz;
    grad[i2*3+0] -= gx; grad[i2*3+1] -= gy; grad[i2*3+2] -= gz;
}

// ---- Angle internals struct (no references in MSL) ----
struct AngleData {
    float cosT;
    float theta_deg;
    float inv_d1;
    float inv_d2;
    float r1[3];
    float r2[3];
};

inline AngleData angle_internals(
    const device float* pos, int i1, int i2, int i3
) {
    AngleData ad;
    for (int d = 0; d < 3; d++) {
        ad.r1[d] = pos[i1*3+d] - pos[i2*3+d];
        ad.r2[d] = pos[i3*3+d] - pos[i2*3+d];
    }
    float d1sq = ad.r1[0]*ad.r1[0] + ad.r1[1]*ad.r1[1] + ad.r1[2]*ad.r1[2];
    float d2sq = ad.r2[0]*ad.r2[0] + ad.r2[1]*ad.r2[1] + ad.r2[2]*ad.r2[2];
    ad.inv_d1 = rsqrt(max(d1sq, 1e-16f));
    ad.inv_d2 = rsqrt(max(d2sq, 1e-16f));
    float dot = ad.r1[0]*ad.r2[0] + ad.r1[1]*ad.r2[1] + ad.r1[2]*ad.r2[2];
    ad.cosT = clamp(dot * ad.inv_d1 * ad.inv_d2, -1.0f, 1.0f);
    ad.theta_deg = RAD_TO_DEG * acos(ad.cosT);
    return ad;
}

// ---- Angle bend energy for one term ----
inline float angle_bend_e(
    const device float* pos, int i1, int i2, int i3,
    float ka, float theta0, bool is_linear
) {
    AngleData ad = angle_internals(pos, i1, i2, i3);
    if (is_linear) {
        return 143.9325f * ka * (1.0f + ad.cosT);
    }
    float dtheta = ad.theta_deg - theta0;
    float cb = -0.4f * DEG_TO_RAD;
    return 0.5f * 143.9325f * DEG_TO_RAD * DEG_TO_RAD * ka * dtheta * dtheta * (1.0f + cb * dtheta);
}

// ---- Angle bend gradient for one term ----
inline void angle_bend_g(
    const device float* pos, device float* grad,
    int i1, int i2, int i3,
    float ka, float theta0, bool is_linear
) {
    AngleData ad = angle_internals(pos, i1, i2, i3);
    // For a linear centre E=k(1+cos(theta)). The cosine can round to -1
    // while the Cartesian derivative is still nonzero.
    float cf = 143.9325f * ka;
    if (!is_linear) {
        float sinTsq = 1.0f - ad.cosT * ad.cosT;
        if (sinTsq < 1e-16f) return;
        float dtheta = ad.theta_deg - theta0;
        float c1 = 143.9325f * DEG_TO_RAD;
        float cbf = -0.4f * DEG_TO_RAD * 1.5f;
        float de = c1 * ka * dtheta * (1.0f + cbf * dtheta);
        cf = de * -rsqrt(max(sinTsq, 1e-16f));
    }
    float r1h[3], r2h[3];
    for (int d = 0; d < 3; d++) { r1h[d] = ad.r1[d] * ad.inv_d1; r2h[d] = ad.r2[d] * ad.inv_d2; }

    for (int d = 0; d < 3; d++) {
        float inter1 = ad.inv_d1 * (r2h[d] - ad.cosT * r1h[d]);
        float inter3 = ad.inv_d2 * (r1h[d] - ad.cosT * r2h[d]);
        float g1 = cf * inter1;
        float g3 = cf * inter3;
        grad[i1*3+d] += g1;
        grad[i3*3+d] += g3;
        grad[i2*3+d] -= (g1 + g3);
    }
}

// ---- Stretch-bend energy for one term ----
inline float stretch_bend_e(
    const device float* pos, int i1, int i2, int i3,
    float r0_ij, float r0_kj, float theta0, float kba_ij, float kba_kj
) {
    AngleData ad = angle_internals(pos, i1, i2, i3);
    float d1 = 1.0f / max(ad.inv_d1, 1e-8f);
    float d2 = 1.0f / max(ad.inv_d2, 1e-8f);
    float dtheta = ad.theta_deg - theta0;
    return (143.9325f * DEG_TO_RAD) * dtheta * ((d1-r0_ij)*kba_ij + (d2-r0_kj)*kba_kj);
}

// ---- Stretch-bend gradient for one term ----
inline void stretch_bend_g(
    const device float* pos, device float* grad,
    int i1, int i2, int i3,
    float r0_ij, float r0_kj, float theta0, float kba_ij, float kba_kj
) {
    AngleData ad = angle_internals(pos, i1, i2, i3);
    float sinTsq = 1.0f - ad.cosT * ad.cosT;
    if (sinTsq < 1e-16f) return;
    float d1 = 1.0f / max(ad.inv_d1, 1e-8f);
    float d2 = 1.0f / max(ad.inv_d2, 1e-8f);
    float invSinT = min(rsqrt(max(sinTsq, 1e-16f)), 1e8f);
    float dtheta = ad.theta_deg - theta0;
    float dr_ij = d1 - r0_ij, dr_kj = d2 - r0_kj;

    float pf = 143.9325f * DEG_TO_RAD;
    float beis = RAD_TO_DEG * (kba_ij*dr_ij + kba_kj*dr_kj) * invSinT;

    float r1h[3], r2h[3];
    for (int d = 0; d < 3; d++) { r1h[d] = ad.r1[d]*ad.inv_d1; r2h[d] = ad.r2[d]*ad.inv_d2; }

    for (int d = 0; d < 3; d++) {
        float inter1 = ad.inv_d1 * (r2h[d] - ad.cosT*r1h[d]);
        float inter3 = ad.inv_d2 * (r1h[d] - ad.cosT*r2h[d]);
        grad[i1*3+d] += pf * (dtheta*r1h[d]*kba_ij - inter1*beis);
        grad[i3*3+d] += pf * (dtheta*r2h[d]*kba_kj - inter3*beis);
        grad[i2*3+d] += pf * (-dtheta*(r1h[d]*kba_ij+r2h[d]*kba_kj) + (inter1+inter3)*beis);
    }
}

// ---- OOP bend energy for one term ----
inline float oop_bend_e(
    const device float* pos, int i1, int i2, int i3, int i4, float koop
) {
    float rJI[3], rJK[3], rJL[3];
    for (int d = 0; d < 3; d++) {
        rJI[d] = pos[i1*3+d] - pos[i2*3+d];
        rJK[d] = pos[i3*3+d] - pos[i2*3+d];
        rJL[d] = pos[i4*3+d] - pos[i2*3+d];
    }
    float idJI = rsqrt(max(rJI[0]*rJI[0]+rJI[1]*rJI[1]+rJI[2]*rJI[2], 1e-16f));
    float idJK = rsqrt(max(rJK[0]*rJK[0]+rJK[1]*rJK[1]+rJK[2]*rJK[2], 1e-16f));
    float idJL = rsqrt(max(rJL[0]*rJL[0]+rJL[1]*rJL[1]+rJL[2]*rJL[2], 1e-16f));
    float nJI[3], nJK[3], nJL[3];
    for (int d = 0; d < 3; d++) { nJI[d]=rJI[d]*idJI; nJK[d]=rJK[d]*idJK; nJL[d]=rJL[d]*idJL; }
    // normal = (-nJI) x nJK
    float nx = (-nJI[1])*nJK[2] - (-nJI[2])*nJK[1];
    float ny = (-nJI[2])*nJK[0] - (-nJI[0])*nJK[2];
    float nz = (-nJI[0])*nJK[1] - (-nJI[1])*nJK[0];
    float inv_nl = rsqrt(max(nx*nx+ny*ny+nz*nz, 1e-16f));
    nx *= inv_nl; ny *= inv_nl; nz *= inv_nl;
    float sinChi = clamp(nJL[0]*nx + nJL[1]*ny + nJL[2]*nz, -1.0f, 1.0f);
    float chi_deg = RAD_TO_DEG * asin(sinChi);
    return 0.5f * 143.9325f * DEG_TO_RAD * DEG_TO_RAD * koop * chi_deg * chi_deg;
}

// ---- OOP bend gradient for one term ----
inline void oop_bend_g(
    const device float* pos, device float* grad,
    int i1, int i2, int i3, int i4, float koop
) {
    float rJI[3], rJK[3], rJL[3];
    for (int d = 0; d < 3; d++) {
        rJI[d] = pos[i1*3+d] - pos[i2*3+d];
        rJK[d] = pos[i3*3+d] - pos[i2*3+d];
        rJL[d] = pos[i4*3+d] - pos[i2*3+d];
    }
    float idJI = rsqrt(max(rJI[0]*rJI[0]+rJI[1]*rJI[1]+rJI[2]*rJI[2], 1e-16f));
    float idJK = rsqrt(max(rJK[0]*rJK[0]+rJK[1]*rJK[1]+rJK[2]*rJK[2], 1e-16f));
    float idJL = rsqrt(max(rJL[0]*rJL[0]+rJL[1]*rJL[1]+rJL[2]*rJL[2], 1e-16f));
    float dJI[3], dJK[3], dJL[3];
    for (int d = 0; d < 3; d++) { dJI[d]=rJI[d]*idJI; dJK[d]=rJK[d]*idJK; dJL[d]=rJL[d]*idJL; }

    float nx = (-dJI[1])*dJK[2] - (-dJI[2])*dJK[1];
    float ny = (-dJI[2])*dJK[0] - (-dJI[0])*dJK[2];
    float nz = (-dJI[0])*dJK[1] - (-dJI[1])*dJK[0];
    float inv_nl = rsqrt(max(nx*nx+ny*ny+nz*nz, 1e-16f));
    nx *= inv_nl; ny *= inv_nl; nz *= inv_nl;

    float sinChi = clamp(dJL[0]*nx + dJL[1]*ny + dJL[2]*nz, -1.0f, 1.0f);
    float cosChiSq = 1.0f - sinChi*sinChi;
    float invCosChi = cosChiSq > 0 ? rsqrt(max(cosChiSq, 1e-16f)) : 1e8f;
    float chi_deg = RAD_TO_DEG * asin(sinChi);

    float cosTheta = clamp(dJI[0]*dJK[0]+dJI[1]*dJK[1]+dJI[2]*dJK[2], -1.0f, 1.0f);
    float invSinTheta = rsqrt(max(1.0f - cosTheta*cosTheta, 1e-8f));

    float dE_dChi = 143.9325f * DEG_TO_RAD * koop * chi_deg;

    float term1 = invCosChi * invSinTheta;
    float term2 = sinChi * invCosChi * invSinTheta * invSinTheta;

    // t1 = dJL x dJK, t2 = dJI x dJL, t3 = dJK x dJI
    float t1[3], t2[3], t3[3];
    t1[0]=dJL[1]*dJK[2]-dJL[2]*dJK[1]; t1[1]=dJL[2]*dJK[0]-dJL[0]*dJK[2]; t1[2]=dJL[0]*dJK[1]-dJL[1]*dJK[0];
    t2[0]=dJI[1]*dJL[2]-dJI[2]*dJL[1]; t2[1]=dJI[2]*dJL[0]-dJI[0]*dJL[2]; t2[2]=dJI[0]*dJL[1]-dJI[1]*dJL[0];
    t3[0]=dJK[1]*dJI[2]-dJK[2]*dJI[1]; t3[1]=dJK[2]*dJI[0]-dJK[0]*dJI[2]; t3[2]=dJK[0]*dJI[1]-dJK[1]*dJI[0];

    for (int d = 0; d < 3; d++) {
        float tg1 = (t1[d]*term1 - (dJI[d]-dJK[d]*cosTheta)*term2) * idJI;
        float tg3 = (t2[d]*term1 - (dJK[d]-dJI[d]*cosTheta)*term2) * idJK;
        float tg4 = (t3[d]*term1 - dJL[d]*sinChi*invCosChi) * idJL;
        float g1 = dE_dChi * tg1;
        float g3 = dE_dChi * tg3;
        float g4 = dE_dChi * tg4;
        grad[i1*3+d] += g1;
        grad[i3*3+d] += g3;
        grad[i4*3+d] += g4;
        grad[i2*3+d] -= (g1 + g3 + g4);
    }
}

// ---- Torsion energy for one term ----
inline float torsion_e(
    const device float* pos, int i1, int i2, int i3, int i4,
    float V1, float V2, float V3
) {
    float dx1[3], dx2[3], dx4[3];
    for (int d = 0; d < 3; d++) {
        dx1[d] = pos[i1*3+d] - pos[i2*3+d];
        dx2[d] = pos[i3*3+d] - pos[i2*3+d];
        dx4[d] = pos[i4*3+d] - pos[i3*3+d];
    }
    float c1[3], c2[3];
    c1[0]=dx1[1]*dx2[2]-dx1[2]*dx2[1]; c1[1]=dx1[2]*dx2[0]-dx1[0]*dx2[2]; c1[2]=dx1[0]*dx2[1]-dx1[1]*dx2[0];
    c2[0]=(-dx2[1])*dx4[2]-(-dx2[2])*dx4[1]; c2[1]=(-dx2[2])*dx4[0]-(-dx2[0])*dx4[2]; c2[2]=(-dx2[0])*dx4[1]-(-dx2[1])*dx4[0];
    float n1sq = c1[0]*c1[0]+c1[1]*c1[1]+c1[2]*c1[2];
    float n2sq = c2[0]*c2[0]+c2[1]*c2[1]+c2[2]*c2[2];
    float comb = n1sq * n2sq;
    if (comb < 1e-16f) return 0.0f;
    float inv_len = rsqrt(comb);
    float cosPhi = clamp((c1[0]*c2[0]+c1[1]*c2[1]+c1[2]*c2[2]) * inv_len, -1.0f, 1.0f);
    float cos2 = 2.0f*cosPhi*cosPhi - 1.0f;
    float cos3 = cosPhi*(4.0f*cosPhi*cosPhi - 3.0f);
    return 0.5f * (V1*(1.0f+cosPhi) + V2*(1.0f-cos2) + V3*(1.0f+cos3));
}

// The derivative with respect to the cosine is finite at ±1. A cosine
// rounded to either endpoint can still come from a nonplanar geometry.
inline float torsion_dE_dcos(float cosPhi, float V1, float V2, float V3) {
    float sinPhiSq = 1.0f - cosPhi*cosPhi;
    float sin2 = 2.0f * cosPhi;
    float sin3 = 3.0f - 4.0f * sinPhiSq;
    return 0.5f * (V1 - 2.0f*V2*sin2 + 3.0f*V3*sin3);
}

// ---- Torsion gradient for one term ----
inline void torsion_g(
    const device float* pos, device float* grad,
    int i1, int i2, int i3, int i4,
    float V1, float V2, float V3
) {
    float dx1[3], dx2[3], dx4[3];
    for (int d = 0; d < 3; d++) {
        dx1[d] = pos[i1*3+d] - pos[i2*3+d];
        dx2[d] = pos[i3*3+d] - pos[i2*3+d];
        dx4[d] = pos[i4*3+d] - pos[i3*3+d];
    }
    float c1[3], c2[3];
    c1[0]=dx1[1]*dx2[2]-dx1[2]*dx2[1]; c1[1]=dx1[2]*dx2[0]-dx1[0]*dx2[2]; c1[2]=dx1[0]*dx2[1]-dx1[1]*dx2[0];
    c2[0]=(-dx2[1])*dx4[2]-(-dx2[2])*dx4[1]; c2[1]=(-dx2[2])*dx4[0]-(-dx2[0])*dx4[2]; c2[2]=(-dx2[0])*dx4[1]-(-dx2[1])*dx4[0];
    float n1sq = c1[0]*c1[0]+c1[1]*c1[1]+c1[2]*c1[2];
    float n2sq = c2[0]*c2[0]+c2[1]*c2[1]+c2[2]*c2[2];
    if (n1sq < 1e-30f || n2sq < 1e-30f) return;
    float in1 = min(rsqrt(n1sq), 1e5f);
    float in2 = min(rsqrt(n2sq), 1e5f);
    for (int d = 0; d < 3; d++) { c1[d]*=in1; c2[d]*=in2; }
    float cosPhi = clamp(c1[0]*c2[0]+c1[1]*c2[1]+c1[2]*c2[2], -1.0f, 1.0f);
    float sinTerm = torsion_dE_dcos(cosPhi, V1, V2, V3);
    float dT0[3], dT1[3];
    for (int d = 0; d < 3; d++) {
        dT0[d] = in1 * (c2[d] - cosPhi*c1[d]);
        dT1[d] = in2 * (c1[d] - cosPhi*c2[d]);
    }
    // Atom 1
    grad[i1*3+0] += sinTerm*(dT0[2]*dx2[1]-dT0[1]*dx2[2]);
    grad[i1*3+1] += sinTerm*(dT0[0]*dx2[2]-dT0[2]*dx2[0]);
    grad[i1*3+2] += sinTerm*(dT0[1]*dx2[0]-dT0[0]*dx2[1]);
    // Atom 4
    grad[i4*3+0] += sinTerm*(dT1[1]*(-dx2[2])-dT1[2]*(-dx2[1]));
    grad[i4*3+1] += sinTerm*(dT1[2]*(-dx2[0])-dT1[0]*(-dx2[2]));
    grad[i4*3+2] += sinTerm*(dT1[0]*(-dx2[1])-dT1[1]*(-dx2[0]));
    // Atom 2
    grad[i2*3+0] += sinTerm*(dT0[1]*(dx2[2]-dx1[2])+dT0[2]*(dx1[1]-dx2[1])+dT1[1]*(-dx4[2])+dT1[2]*dx4[1]);
    grad[i2*3+1] += sinTerm*(dT0[0]*(dx1[2]-dx2[2])+dT0[2]*(dx2[0]-dx1[0])+dT1[0]*dx4[2]+dT1[2]*(-dx4[0]));
    grad[i2*3+2] += sinTerm*(dT0[0]*(dx2[1]-dx1[1])+dT0[1]*(dx1[0]-dx2[0])+dT1[0]*(-dx4[1])+dT1[1]*dx4[0]);
    // Atom 3
    grad[i3*3+0] += sinTerm*(dT0[1]*dx1[2]+dT0[2]*(-dx1[1])+dT1[1]*(dx4[2]+dx2[2])+dT1[2]*(-dx4[1]-dx2[1]));
    grad[i3*3+1] += sinTerm*(dT0[0]*(-dx1[2])+dT0[2]*dx1[0]+dT1[0]*(-dx4[2]-dx2[2])+dT1[2]*(dx4[0]+dx2[0]));
    grad[i3*3+2] += sinTerm*(dT0[0]*dx1[1]+dT0[1]*(-dx1[0])+dT1[0]*(dx4[1]+dx2[1])+dT1[1]*(-dx4[0]-dx2[0]));
}

// ---- Van der Waals energy (Buffered 14-7) for one pair ----
inline float vdw_e(
    const device float* pos, int i1, int i2, float R_star, float epsilon
) {
    float dx = pos[i1*3+0]-pos[i2*3+0];
    float dy = pos[i1*3+1]-pos[i2*3+1];
    float dz = pos[i1*3+2]-pos[i2*3+2];
    float d = sqrt(max(dx*dx+dy*dy+dz*dz, 1e-16f));
    float rho = d / max(R_star, 1e-8f);
    float rho7 = rho*rho*rho*rho*rho*rho*rho;
    float t = 1.07f / (rho + 0.07f);
    float t7 = t*t*t*t*t*t*t;
    return epsilon * t7 * (1.12f / (rho7 + 0.12f) - 2.0f);
}

// ---- Van der Waals gradient for one pair ----
inline void vdw_g(
    const device float* pos, device float* grad,
    int i1, int i2, float R_star, float epsilon
) {
    float dx = pos[i1*3+0]-pos[i2*3+0];
    float dy = pos[i1*3+1]-pos[i2*3+1];
    float dz = pos[i1*3+2]-pos[i2*3+2];
    float d2 = dx*dx+dy*dy+dz*dz;
    float d = sqrt(max(d2, 1e-16f));
    float inv_d = (d > 1e-8f) ? 1.0f / d : 0.0f;
    float inv_R = 1.0f / max(R_star, 1e-8f);
    float q = d * inv_R;
    float q2=q*q, q6=q2*q2*q2, q7=q6*q;
    float q7p = q7 + 0.12f;
    float inv_q7p = 1.0f / max(q7p, 1e-30f);
    float t = 1.07f / (q + 0.07f);
    float t2=t*t, t7=t2*t2*t2*t;
    float dE_dr = epsilon * inv_R * t7 * (-7.84f*q6*inv_q7p*inv_q7p + (-7.84f*inv_q7p+14.0f)/(q+0.07f));
    float f = dE_dr * inv_d;
    grad[i1*3+0]+=f*dx; grad[i1*3+1]+=f*dy; grad[i1*3+2]+=f*dz;
    grad[i2*3+0]-=f*dx; grad[i2*3+1]-=f*dy; grad[i2*3+2]-=f*dz;
}

// ---- Electrostatic energy for one pair ----
inline float ele_e(
    const device float* pos, int i1, int i2,
    float charge_term, int diel_model, bool is_1_4
) {
    float dx = pos[i1*3+0]-pos[i2*3+0];
    float dy = pos[i1*3+1]-pos[i2*3+1];
    float dz = pos[i1*3+2]-pos[i2*3+2];
    float d = sqrt(max(dx*dx+dy*dy+dz*dz, 1e-16f));
    float dpd = d + 0.05f;
    float denom = (diel_model == 2) ? dpd*dpd : dpd;
    float scale = is_1_4 ? 0.75f : 1.0f;
    return 332.0716f * charge_term * scale / denom;
}

// ---- Electrostatic gradient for one pair ----
inline void ele_g(
    const device float* pos, device float* grad,
    int i1, int i2,
    float charge_term, int diel_model, bool is_1_4
) {
    float dx = pos[i1*3+0]-pos[i2*3+0];
    float dy = pos[i1*3+1]-pos[i2*3+1];
    float dz = pos[i1*3+2]-pos[i2*3+2];
    float d2 = dx*dx+dy*dy+dz*dz;
    float d = sqrt(max(d2, 1e-16f));
    float inv_d = (d > 1e-8f) ? 1.0f / d : 0.0f;
    float dpd = d + 0.05f;
    float n = (float)diel_model;
    float scale = is_1_4 ? 0.75f : 1.0f;
    float denom_np1 = (diel_model == 2) ? dpd*dpd*dpd : dpd*dpd;
    float dE_dd = -332.0716f * n * charge_term * scale / max(denom_np1, 1e-30f);
    float f = dE_dd * inv_d;
    grad[i1*3+0]+=f*dx; grad[i1*3+1]+=f*dy; grad[i1*3+2]+=f*dz;
    grad[i2*3+0]-=f*dx; grad[i2*3+1]-=f*dy; grad[i2*3+2]-=f*dz;
}

// ---- Threadgroup parallel helpers (used by TG kernel) ----

// With MMFF_TG32 (the launcher's TG_SIZE == 32) the threadgroup is exactly
// one SIMD-group: reductions run in registers with xor-shuffles, no
// threadgroup memory or barriers. The shuffle distances (16, 8, 4, 2, 1) are
// the tree's strides, so every partial sum pairs the same operands in the
// same order and every lane ends with the tree's exact value.
#ifndef MMFF_TG32
#define MMFF_TG32 0
#endif

inline float lane_sum32(float v) {
    v += simd_shuffle_xor(v, 16);
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

// Reads s[tid], which the calling lane has just written.
inline float tg_reduce_sum(threadgroup float* s, uint tid, uint n) {
#if MMFF_TG32
    return lane_sum32(s[tid]);
#else
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = n / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return s[0];
#endif
}

inline float tg_reduce_max_v(float v, threadgroup float* s, uint tid, uint n) {
#if MMFF_TG32
    v = max(v, simd_shuffle_xor(v, 16));
    v = max(v, simd_shuffle_xor(v, 8));
    v = max(v, simd_shuffle_xor(v, 4));
    v = max(v, simd_shuffle_xor(v, 2));
    v = max(v, simd_shuffle_xor(v, 1));
    return v;
#else
    s[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = n / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s[tid] = max(s[tid], s[tid + stride]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float r = s[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
#endif
}

// Element-wise helpers: lane tid only touches elements tid, tid+tg_size, ...,
// as does every element-wise loop of the kernels, so they need no barrier.
// Barriers remain where a lane reads what another lane wrote (positions
// before an energy or gradient evaluation, the gradient after phase 2, the
// BFGS Hessian and the vectors its products read).
inline void parallel_copy(device float* dst, const device float* src,
                           int n, uint tid, uint tpm) {
    for (int i = (int)tid; i < n; i += (int)tpm) dst[i] = src[i];
}

inline void parallel_neg_copy(device float* dst, const device float* src,
                               int n, uint tid, uint tpm) {
    for (int i = (int)tid; i < n; i += (int)tpm) dst[i] = -src[i];
}

inline float parallel_dot(const device float* a, const device float* b,
                           int n, uint tid, uint tpm, threadgroup float* shared) {
    float local_sum = 0.0f;
    for (int i = (int)tid; i < n; i += (int)tpm) local_sum += a[i] * b[i];
    shared[tid] = local_sum;
    return tg_reduce_sum(shared, tid, tpm);
}

inline void scale_grad_serial(device float* grad, int n_terms, thread float& grad_scale, bool pre_loop) {
    if (pre_loop) {
        grad_scale = GRAD_SCALE_INIT;
    }
    float scale = grad_scale;
    float max_grad = 0.0f;
    for (int i = 0; i < n_terms; i++) {
        grad[i] *= scale;
        max_grad = max(max_grad, abs(grad[i]));
    }
    while (max_grad > GRAD_CAP && isfinite(max_grad)) {
        scale *= 0.5f;
        max_grad = 0.0f;
        for (int i = 0; i < n_terms; i++) {
            grad[i] *= 0.5f;
            max_grad = max(max_grad, abs(grad[i]));
        }
    }
    grad_scale = scale;
}

// =====================================================================
// Parallel gradient (GRAD_MODE 1): all lanes of the threadgroup.
//
// Phase 1 strides the pair terms (bond, vdW, electrostatic) over the lanes
// and stores each term's scalar force factor f. Phase 2 gives each lane whole
// atoms; a lane walks, through a per-molecule CSR "terms per atom" index, the
// terms touching its atom in the serial loop's order (type, then term, then
// role) and adds exactly what the serial *_g helper adds to that atom, written
// with the same expressions (a pair term from its stored f; a bonded term by
// re-evaluating it and keeping its own role's vector). Every component is the
// same float sum taken in the same order as SEQ_COMPUTE_EG: deterministic and
// bit-identical, with no atomics. The serial energy sum SEQ_COMPUTE_EG also
// computed was discarded by both kernels and is not formed here.
// =====================================================================
#ifndef GRAD_MODE
#define GRAD_MODE 0
#endif

inline float bond_stretch_f(const device float* pos, int i1, int i2, float kb, float r0) {
    float dx = pos[i1*3+0] - pos[i2*3+0];
    float dy = pos[i1*3+1] - pos[i2*3+1];
    float dz = pos[i1*3+2] - pos[i2*3+2];
    float d2 = dx*dx + dy*dy + dz*dz;
    float d = sqrt(max(d2, 1e-16f));
    float inv_d = (d > 1e-8f) ? 1.0f / d : 0.0f;
    float dr = d - r0;
    float de_dr = 143.9325f * kb * dr * (1.0f - 3.0f * dr + (14.0f/3.0f) * dr * dr);
    float f = de_dr * inv_d;
    return f;
}

inline float vdw_f(const device float* pos, int i1, int i2, float R_star, float epsilon) {
    float dx = pos[i1*3+0]-pos[i2*3+0];
    float dy = pos[i1*3+1]-pos[i2*3+1];
    float dz = pos[i1*3+2]-pos[i2*3+2];
    float d2 = dx*dx+dy*dy+dz*dz;
    float d = sqrt(max(d2, 1e-16f));
    float inv_d = (d > 1e-8f) ? 1.0f / d : 0.0f;
    float inv_R = 1.0f / max(R_star, 1e-8f);
    float q = d * inv_R;
    float q2=q*q, q6=q2*q2*q2, q7=q6*q;
    float q7p = q7 + 0.12f;
    float inv_q7p = 1.0f / max(q7p, 1e-30f);
    float t = 1.07f / (q + 0.07f);
    float t2=t*t, t7=t2*t2*t2*t;
    float dE_dr = epsilon * inv_R * t7 * (-7.84f*q6*inv_q7p*inv_q7p + (-7.84f*inv_q7p+14.0f)/(q+0.07f));
    float f = dE_dr * inv_d;
    return f;
}

inline float ele_f(const device float* pos, int i1, int i2,
    float charge_term, int diel_model, bool is_1_4) {
    float dx = pos[i1*3+0]-pos[i2*3+0];
    float dy = pos[i1*3+1]-pos[i2*3+1];
    float dz = pos[i1*3+2]-pos[i2*3+2];
    float d2 = dx*dx+dy*dy+dz*dz;
    float d = sqrt(max(d2, 1e-16f));
    float inv_d = (d > 1e-8f) ? 1.0f / d : 0.0f;
    float dpd = d + 0.05f;
    float n = (float)diel_model;
    float scale = is_1_4 ? 0.75f : 1.0f;
    float denom_np1 = (diel_model == 2) ? dpd*dpd*dpd : dpd*dpd;
    float dE_dd = -332.0716f * n * charge_term * scale / max(denom_np1, 1e-30f);
    float f = dE_dd * inv_d;
    return f;
}

// role: 0 = i1, 1 = i2 (apex), 2 = i3
inline void angle_bend_g_role(const device float* pos, thread float* acc, int role,
    int i1, int i2, int i3, float ka, float theta0, bool is_linear) {
    AngleData ad = angle_internals(pos, i1, i2, i3);
    // For a linear centre E=k(1+cos(theta)). The cosine can round to -1
    // while the Cartesian derivative is still nonzero.
    float cf = 143.9325f * ka;
    if (!is_linear) {
        float sinTsq = 1.0f - ad.cosT * ad.cosT;
        if (sinTsq < 1e-16f) return;
        float dtheta = ad.theta_deg - theta0;
        float c1 = 143.9325f * DEG_TO_RAD;
        float cbf = -0.4f * DEG_TO_RAD * 1.5f;
        float de = c1 * ka * dtheta * (1.0f + cbf * dtheta);
        cf = de * -rsqrt(max(sinTsq, 1e-16f));
    }
    float r1h[3], r2h[3];
    for (int d = 0; d < 3; d++) { r1h[d] = ad.r1[d] * ad.inv_d1; r2h[d] = ad.r2[d] * ad.inv_d2; }
    for (int d = 0; d < 3; d++) {
        float inter1 = ad.inv_d1 * (r2h[d] - ad.cosT * r1h[d]);
        float inter3 = ad.inv_d2 * (r1h[d] - ad.cosT * r2h[d]);
        float g1 = cf * inter1;
        float g3 = cf * inter3;
        if (role == 0) acc[d] += g1;
        else if (role == 2) acc[d] += g3;
        else acc[d] -= (g1 + g3);
    }
}

// role: 0 = i1, 1 = i2 (apex), 2 = i3
inline void stretch_bend_g_role(const device float* pos, thread float* acc, int role,
    int i1, int i2, int i3,
    float r0_ij, float r0_kj, float theta0, float kba_ij, float kba_kj) {
    AngleData ad = angle_internals(pos, i1, i2, i3);
    float sinTsq = 1.0f - ad.cosT * ad.cosT;
    if (sinTsq < 1e-16f) return;
    float d1 = 1.0f / max(ad.inv_d1, 1e-8f);
    float d2 = 1.0f / max(ad.inv_d2, 1e-8f);
    float invSinT = min(rsqrt(max(sinTsq, 1e-16f)), 1e8f);
    float dtheta = ad.theta_deg - theta0;
    float dr_ij = d1 - r0_ij, dr_kj = d2 - r0_kj;
    float pf = 143.9325f * DEG_TO_RAD;
    float beis = RAD_TO_DEG * (kba_ij*dr_ij + kba_kj*dr_kj) * invSinT;
    float r1h[3], r2h[3];
    for (int d = 0; d < 3; d++) { r1h[d] = ad.r1[d]*ad.inv_d1; r2h[d] = ad.r2[d]*ad.inv_d2; }
    for (int d = 0; d < 3; d++) {
        float inter1 = ad.inv_d1 * (r2h[d] - ad.cosT*r1h[d]);
        float inter3 = ad.inv_d2 * (r1h[d] - ad.cosT*r2h[d]);
        if (role == 0) acc[d] += pf * (dtheta*r1h[d]*kba_ij - inter1*beis);
        else if (role == 2) acc[d] += pf * (dtheta*r2h[d]*kba_kj - inter3*beis);
        else acc[d] += pf * (-dtheta*(r1h[d]*kba_ij+r2h[d]*kba_kj) + (inter1+inter3)*beis);
    }
}

// role: 0 = i1, 1 = i2 (centre), 2 = i3, 3 = i4
inline void oop_bend_g_role(const device float* pos, thread float* acc, int role,
    int i1, int i2, int i3, int i4, float koop) {
    float rJI[3], rJK[3], rJL[3];
    for (int d = 0; d < 3; d++) {
        rJI[d] = pos[i1*3+d] - pos[i2*3+d];
        rJK[d] = pos[i3*3+d] - pos[i2*3+d];
        rJL[d] = pos[i4*3+d] - pos[i2*3+d];
    }
    float idJI = rsqrt(max(rJI[0]*rJI[0]+rJI[1]*rJI[1]+rJI[2]*rJI[2], 1e-16f));
    float idJK = rsqrt(max(rJK[0]*rJK[0]+rJK[1]*rJK[1]+rJK[2]*rJK[2], 1e-16f));
    float idJL = rsqrt(max(rJL[0]*rJL[0]+rJL[1]*rJL[1]+rJL[2]*rJL[2], 1e-16f));
    float dJI[3], dJK[3], dJL[3];
    for (int d = 0; d < 3; d++) { dJI[d]=rJI[d]*idJI; dJK[d]=rJK[d]*idJK; dJL[d]=rJL[d]*idJL; }
    float nx = (-dJI[1])*dJK[2] - (-dJI[2])*dJK[1];
    float ny = (-dJI[2])*dJK[0] - (-dJI[0])*dJK[2];
    float nz = (-dJI[0])*dJK[1] - (-dJI[1])*dJK[0];
    float inv_nl = rsqrt(max(nx*nx+ny*ny+nz*nz, 1e-16f));
    nx *= inv_nl; ny *= inv_nl; nz *= inv_nl;
    float sinChi = clamp(dJL[0]*nx + dJL[1]*ny + dJL[2]*nz, -1.0f, 1.0f);
    float cosChiSq = 1.0f - sinChi*sinChi;
    float invCosChi = cosChiSq > 0 ? rsqrt(max(cosChiSq, 1e-16f)) : 1e8f;
    float chi_deg = RAD_TO_DEG * asin(sinChi);
    float cosTheta = clamp(dJI[0]*dJK[0]+dJI[1]*dJK[1]+dJI[2]*dJK[2], -1.0f, 1.0f);
    float invSinTheta = rsqrt(max(1.0f - cosTheta*cosTheta, 1e-8f));
    float dE_dChi = 143.9325f * DEG_TO_RAD * koop * chi_deg;
    float term1 = invCosChi * invSinTheta;
    float term2 = sinChi * invCosChi * invSinTheta * invSinTheta;
    float t1[3], t2[3], t3[3];
    t1[0]=dJL[1]*dJK[2]-dJL[2]*dJK[1]; t1[1]=dJL[2]*dJK[0]-dJL[0]*dJK[2]; t1[2]=dJL[0]*dJK[1]-dJL[1]*dJK[0];
    t2[0]=dJI[1]*dJL[2]-dJI[2]*dJL[1]; t2[1]=dJI[2]*dJL[0]-dJI[0]*dJL[2]; t2[2]=dJI[0]*dJL[1]-dJI[1]*dJL[0];
    t3[0]=dJK[1]*dJI[2]-dJK[2]*dJI[1]; t3[1]=dJK[2]*dJI[0]-dJK[0]*dJI[2]; t3[2]=dJK[0]*dJI[1]-dJK[1]*dJI[0];
    for (int d = 0; d < 3; d++) {
        float tg1 = (t1[d]*term1 - (dJI[d]-dJK[d]*cosTheta)*term2) * idJI;
        float tg3 = (t2[d]*term1 - (dJK[d]-dJI[d]*cosTheta)*term2) * idJK;
        float tg4 = (t3[d]*term1 - dJL[d]*sinChi*invCosChi) * idJL;
        float g1 = dE_dChi * tg1;
        float g3 = dE_dChi * tg3;
        float g4 = dE_dChi * tg4;
        if (role == 0) acc[d] += g1;
        else if (role == 2) acc[d] += g3;
        else if (role == 3) acc[d] += g4;
        else acc[d] -= (g1 + g3 + g4);
    }
}

// role: 0 = i1, 1 = i2, 2 = i3, 3 = i4
inline void torsion_g_role(const device float* pos, thread float* acc, int role,
    int i1, int i2, int i3, int i4, float V1, float V2, float V3) {
    float dx1[3], dx2[3], dx4[3];
    for (int d = 0; d < 3; d++) {
        dx1[d] = pos[i1*3+d] - pos[i2*3+d];
        dx2[d] = pos[i3*3+d] - pos[i2*3+d];
        dx4[d] = pos[i4*3+d] - pos[i3*3+d];
    }
    float c1[3], c2[3];
    c1[0]=dx1[1]*dx2[2]-dx1[2]*dx2[1]; c1[1]=dx1[2]*dx2[0]-dx1[0]*dx2[2]; c1[2]=dx1[0]*dx2[1]-dx1[1]*dx2[0];
    c2[0]=(-dx2[1])*dx4[2]-(-dx2[2])*dx4[1]; c2[1]=(-dx2[2])*dx4[0]-(-dx2[0])*dx4[2]; c2[2]=(-dx2[0])*dx4[1]-(-dx2[1])*dx4[0];
    float n1sq = c1[0]*c1[0]+c1[1]*c1[1]+c1[2]*c1[2];
    float n2sq = c2[0]*c2[0]+c2[1]*c2[1]+c2[2]*c2[2];
    if (n1sq < 1e-30f || n2sq < 1e-30f) return;
    float in1 = min(rsqrt(n1sq), 1e5f);
    float in2 = min(rsqrt(n2sq), 1e5f);
    for (int d = 0; d < 3; d++) { c1[d]*=in1; c2[d]*=in2; }
    float cosPhi = clamp(c1[0]*c2[0]+c1[1]*c2[1]+c1[2]*c2[2], -1.0f, 1.0f);
    float sinTerm = torsion_dE_dcos(cosPhi, V1, V2, V3);
    float dT0[3], dT1[3];
    for (int d = 0; d < 3; d++) {
        dT0[d] = in1 * (c2[d] - cosPhi*c1[d]);
        dT1[d] = in2 * (c1[d] - cosPhi*c2[d]);
    }
    if (role == 0) {
        acc[0] += sinTerm*(dT0[2]*dx2[1]-dT0[1]*dx2[2]);
        acc[1] += sinTerm*(dT0[0]*dx2[2]-dT0[2]*dx2[0]);
        acc[2] += sinTerm*(dT0[1]*dx2[0]-dT0[0]*dx2[1]);
    } else if (role == 3) {
        acc[0] += sinTerm*(dT1[1]*(-dx2[2])-dT1[2]*(-dx2[1]));
        acc[1] += sinTerm*(dT1[2]*(-dx2[0])-dT1[0]*(-dx2[2]));
        acc[2] += sinTerm*(dT1[0]*(-dx2[1])-dT1[1]*(-dx2[0]));
    } else if (role == 1) {
        acc[0] += sinTerm*(dT0[1]*(dx2[2]-dx1[2])+dT0[2]*(dx1[1]-dx2[1])+dT1[1]*(-dx4[2])+dT1[2]*dx4[1]);
        acc[1] += sinTerm*(dT0[0]*(dx1[2]-dx2[2])+dT0[2]*(dx2[0]-dx1[0])+dT1[0]*dx4[2]+dT1[2]*(-dx4[0]));
        acc[2] += sinTerm*(dT0[0]*(dx2[1]-dx1[1])+dT0[1]*(dx1[0]-dx2[0])+dT1[0]*(-dx4[1])+dT1[1]*dx4[0]);
    } else {
        acc[0] += sinTerm*(dT0[1]*dx1[2]+dT0[2]*(-dx1[1])+dT1[1]*(dx4[2]+dx2[2])+dT1[2]*(-dx4[1]-dx2[1]));
        acc[1] += sinTerm*(dT0[0]*(-dx1[2])+dT0[2]*dx1[0]+dT1[0]*(-dx4[2]-dx2[2])+dT1[2]*(dx4[0]+dx2[0]));
        acc[2] += sinTerm*(dT0[0]*dx1[1]+dT0[1]*(-dx1[0])+dT1[0]*(dx4[1]+dx2[1])+dT1[1]*(-dx4[0]-dx2[0]));
    }
}

// Expects in scope: tid, tg_size, n_atoms, n_mols_cfg, atom_start, mol_idx,
// the *_s/*_e term ranges, ts_stride, out_pos, my_grad, the term arrays,
// csr_meta = [conf_to_mol (C) | slot_base (N+1)], csr_off, csr_ent2 and the
// pf_bond / pf_vdw / pf_ele scratch slices (indexed by global term).
#define MMFF_PAR_GRADIENT() \
    { \
        for (int t = b_s + (int)tid; t < b_e; t += (int)tg_size) \
            pf_bond[t] = bond_stretch_f(out_pos, bond_pairs[t*2], bond_pairs[t*2+1], bond_params[t*2], bond_params[t*2+1]); \
        for (int t = v_s + (int)tid; t < v_e; t += (int)tg_size) \
            pf_vdw[t] = vdw_f(out_pos, vdw_pairs[t*2], vdw_pairs[t*2+1], vdw_params[t*2], vdw_params[t*2+1]); \
        for (int t = e_s + (int)tid; t < e_e; t += (int)tg_size) \
            pf_ele[t] = ele_f(out_pos, ele_pairs[t*2], ele_pairs[t*2+1], ele_params[t*3], (int)ele_params[t*3+1], ele_params[t*3+2]>0.5f); \
        threadgroup_barrier(mem_flags::mem_device); \
        const int _slot0 = csr_meta[n_mols_cfg + csr_meta[mol_idx]]; \
        const int _tstart[7] = {b_s, a_s, sb_s, o_s, t_s, v_s, e_s}; \
        for (int a = (int)tid; a < n_atoms; a += (int)tg_size) { \
            float acc[3] = {0.0f, 0.0f, 0.0f}; \
            float own[3]; \
            for (int d = 0; d < 3; d++) own[d] = out_pos[(atom_start + a)*3 + d]; \
            for (int T = 0; T < 7; T++) { \
                int sl = _slot0 + T * n_atoms + a; \
                for (int e = csr_off[sl]; e < csr_off[sl + 1]; e++) { \
                    int en = csr_ent2[2*e]; \
                    int t = _tstart[T] + (en >> 2); int role = en & 3; \
                    if (T == 0 || T == 5 || T == 6) { \
                        int other = atom_start + csr_ent2[2*e + 1]; \
                        float po[3]; \
                        for (int d = 0; d < 3; d++) po[d] = out_pos[other*3 + d]; \
                        float dx = (role == 0) ? (own[0] - po[0]) : (po[0] - own[0]); \
                        float dy = (role == 0) ? (own[1] - po[1]) : (po[1] - own[1]); \
                        float dz = (role == 0) ? (own[2] - po[2]) : (po[2] - own[2]); \
                        if (T == 0) { \
                            float f = pf_bond[t]; \
                            float gx = f * dx, gy = f * dy, gz = f * dz; \
                            if (role == 0) { acc[0] += gx; acc[1] += gy; acc[2] += gz; } \
                            else { acc[0] -= gx; acc[1] -= gy; acc[2] -= gz; } \
                        } else { \
                            float f = (T == 5) ? pf_vdw[t] : pf_ele[t]; \
                            if (role == 0) { acc[0]+=f*dx; acc[1]+=f*dy; acc[2]+=f*dz; } \
                            else { acc[0]-=f*dx; acc[1]-=f*dy; acc[2]-=f*dz; } \
                        } \
                    } else if (T == 1) { \
                        angle_bend_g_role(out_pos, acc, role, angle_trips[t*3], angle_trips[t*3+1], angle_trips[t*3+2], \
                            angle_params[t*3], angle_params[t*3+1], angle_params[t*3+2] > 0.5f); \
                    } else if (T == 2) { \
                        stretch_bend_g_role(out_pos, acc, role, sb_trips[t*3], sb_trips[t*3+1], sb_trips[t*3+2], \
                            sb_params[t*5], sb_params[t*5+1], sb_params[t*5+2], sb_params[t*5+3], sb_params[t*5+4]); \
                    } else if (T == 3) { \
                        oop_bend_g_role(out_pos, acc, role, oop_quads[t*4], oop_quads[t*4+1], oop_quads[t*4+2], oop_quads[t*4+3], oop_params[t]); \
                    } else { \
                        torsion_g_role(out_pos, acc, role, tor_quads[t*4], tor_quads[t*4+1], tor_quads[t*4+2], tor_quads[t*4+3], \
                            tor_params[t*3], tor_params[t*3+1], tor_params[t*3+2]); \
                    } \
                } \
            } \
            for (int d = 0; d < 3; d++) my_grad[a*3 + d] = acc[d]; \
        } \
        threadgroup_barrier(mem_flags::mem_device); \
    }

// scale_grad_serial with the element loop spread over the lanes. Each element
// is scaled independently and max() does not depend on order, so the result
// is the serial one. Every lane returns the same scale.
inline float scale_grad_parallel(device float* grad, int n_terms, float scale,
    uint tid, uint tg_size, threadgroup float* red) {
    float lmax = 0.0f;
    for (int i = (int)tid; i < n_terms; i += (int)tg_size) {
        grad[i] *= scale;
        lmax = max(lmax, abs(grad[i]));
    }
    float max_grad = tg_reduce_max_v(lmax, red, tid, tg_size);
    while (max_grad > GRAD_CAP && isfinite(max_grad)) {
        scale *= 0.5f;
        lmax = 0.0f;
        for (int i = (int)tid; i < n_terms; i += (int)tg_size) {
            grad[i] *= 0.5f;
            lmax = max(lmax, abs(grad[i]));
        }
        max_grad = tg_reduce_max_v(lmax, red, tid, tg_size);
    }
    return scale;
}

// A nearly collinear triple with a bent equilibrium geometry can generate
// enormous torsional derivatives. Move its centre away from the line in the
// current bend plane before learning any inverse curvature from such a step.
// This is only a trial direction. Acceptance still requires lower MMFF energy.
// MLX passes short input buffers via the constant address space.
template<typename AngleIndices, typename AngleParameters>
inline bool mmff_bend_direction(const device float* pos, device float* direction,
                                AngleIndices trips, AngleParameters params,
                                int begin, int end) {
    bool found = false;
    for (int t = begin; t < end; ++t) {
        if (params[3*t+2] > 0.5f || params[3*t+1] >= 165.0f) continue;
        int i = 3*trips[3*t], j = 3*trips[3*t+1], k = 3*trips[3*t+2];
        float3 centre = float3(pos[j], pos[j+1], pos[j+2]);
        float3 a = float3(pos[i], pos[i+1], pos[i+2]) - centre;
        float3 b = float3(pos[k], pos[k+1], pos[k+2]) - centre;
        if (dot(a,a) < 1e-12f || dot(b,b) < 1e-12f) continue;
        a = normalize(a);
        b = normalize(b);
        if (dot(a,b) > -0.99999f) continue;
        float3 bend = cross(cross(a,b),a);
        if (dot(bend,bend) < 1e-12f) {
            float3 axis = abs(a.x) < 0.8f ? float3(1,0,0) : float3(0,1,0);
            bend = cross(axis,a);
        }
        bend = normalize(bend);
        for (int d = 0; d < 3; ++d) direction[j+d] -= 0.25f * bend[d];
        found = true;
    }
    return found;
}

// Shared convergence criterion for both threadgroup minimizers.
inline bool mmff_converged(const device float* grad, const device float* pos,
                           int n, float energy, float scale, float grad_tol, float force_tol,
                           threadgroup float* red, uint tid, uint size) {
    float local = 0.0f;
    for (int i = (int)tid; i < n; i += (int)size) {
        float g = abs(grad[i]);
        if (force_tol == 0.0f) g *= max(abs(pos[i]), 1.0f);
        local = max(local, isfinite(g) ? g : INFINITY);
    }
    float peak = tg_reduce_max_v(local, red, tid, size);
    if (!isfinite(energy) || !isfinite(peak)) return false;
    return force_tol > 0.0f ? peak <= force_tol : peak / max(energy * scale, 1.0f) < grad_tol;
}

#if GRAD_MODE == 1
#define MMFF_RAW_GRADIENT() MMFF_PAR_GRADIENT()
#define MMFF_SCALE_GRADIENT() \
    grad_scale_l = scale_grad_parallel(my_grad, n_terms, grad_scale_l, tid, tg_size, tg_reduce)
#else
#define MMFF_RAW_GRADIENT() { \
    threadgroup_barrier(mem_flags::mem_device); \
    float discarded = 0.0f; \
    SEQ_COMPUTE_EG(discarded); \
}
#define MMFF_SCALE_GRADIENT() { \
    if (tid == 0) { \
        scale_grad_serial(my_grad, n_terms, grad_scale_l, false); \
        tg_grad_scale_shared = grad_scale_l; \
    } \
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup); \
    grad_scale_l = tg_grad_scale_shared; \
}
#endif

// Try bending only initially degenerate triples, before the first gradient
// sets the optimizer scale. Close to 180 degrees, roundoff can reverse
// the bend normal. Try both signs before each halving of the step length.
// Accept one step only if the full energy falls.
// The initial geometry is restored exactly if all trial lengths fail.

#define MMFF_INITIAL_BEND() { \
    if (tid == 0) { \
        for (int i = 0; i < n_terms; ++i) my_dir[i] = 0.0f; \
        tg_bend = mmff_bend_direction(out_pos, work_dir, angle_trips, angle_params, a_s, a_e); \
    } \
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup); \
    if (tg_bend) { \
        parallel_copy(my_old_pos, my_pos, n_terms, tid, tg_size); \
        for (int attempt = 0; attempt < 18; ++attempt) { \
            float lam = ((attempt & 1) ? -1.0f : 1.0f) / float(1 << (attempt / 2)); \
            for (int i = (int)tid; i < n_terms; i += (int)tg_size) \
                my_pos[i] = my_old_pos[i] + lam * my_dir[i]; \
            threadgroup_barrier(mem_flags::mem_device); \
            float trial; \
            PAR_COMPUTE_E(trial); \
            if (isfinite(trial) && trial < energy) { \
                energy = trial; \
                first_iter = 1; \
                break; \
            } \
        } \
        if (first_iter == 0) parallel_copy(my_pos, my_old_pos, n_terms, tid, tg_size); \
        threadgroup_barrier(mem_flags::mem_device); \
    } \
}

// At the FP32 energy floor, integrate the slope along the *actual* rounded
// displacement in absolute-force mode. The scaled mode keeps the existing
// approximate Wolfe test. Restore the old gradient on every rejected trial.

#define MMFF_CHECK_TRIAL(OLD_GRAD) { \
    float delta_e = trial_e - old_energy; \
    float noise = 1.6e-6f * (fabs(old_energy) + 8.0f); \
    bool near_floor = absolute_force \
        ? fabs(delta_e) < 0.001f && -lam * slope < 0.001f \
        : !accept && fabs(delta_e) <= noise && -lam * slope <= 4.0f * noise * grad_scale_l; \
    if (isfinite(delta_e) && near_floor) { \
        parallel_copy(OLD_GRAD, my_grad, n_terms, tid, tg_size); \
        MMFF_RAW_GRADIENT(); \
        if (absolute_force) { \
            float before = 0.0f, after = 0.0f; \
            for (int i = (int)tid; i < n_terms; i += (int)tg_size) { \
                float step = my_pos[i] - my_old_pos[i]; \
                before += step * OLD_GRAD[i]; \
                after += step * my_grad[i]; \
            } \
            tg_reduce[tid] = before; \
            before = tg_reduce_sum(tg_reduce, tid, tg_size); \
            tg_reduce[tid] = after; \
            after = tg_reduce_sum(tg_reduce, tid, tg_size); \
            accept = before < 0.0f && before + after <= 2.0f * FUNCTOL * before; \
        } else { \
            float last = parallel_dot(my_dir, my_grad, n_terms, tid, tg_size, tg_reduce) * grad_scale_l; \
            accept = isfinite(last) && last >= 0.9f * slope && last <= -0.8f * slope; \
        } \
        if (accept) trial_gradient_ready = true; \
        else parallel_copy(my_grad, OLD_GRAD, n_terms, tid, tg_size); \
    } \
}
