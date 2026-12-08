"""Separar un modelo en partes (tapa, cuerpo, brazos, ruedas…) sin IA: funciona en CPU y GPU.

Segmentación espectral guiada por la forma (idea de Liu y Zhang / Katz y Tal):
  1. Una copia reducida (~6 mil caras) da el grafo de caras vecinas.
  2. Cortar por un pliegue cóncavo (donde una pieza se junta con otra) "cuesta" poco; cortar por
     una superficie lisa o convexa cuesta mucho. Con esos pesos se calcula el laplaciano del grafo.
  3. Sus primeros vectores propios agrupados con k-means dan las partes; k se elige solo (salto de
     valores propios) o lo pone el usuario.
  4. Cada parte se limpia (trozos sueltos pequeños pasan a la parte vecina) y la etiqueta se lleva al
     modelo completo por la cara más cercana. El modelo original no se toca: conserva UV y textura.
Las piezas que ya estaban sueltas (componentes separados) siempre son partes distintas.
"""
from __future__ import annotations

import numpy as np
import trimesh

PALETTE = [(230, 80, 80), (80, 170, 240), (250, 200, 60), (120, 210, 110), (190, 110, 230),
           (250, 140, 60), (90, 220, 200), (240, 120, 180), (160, 160, 160), (130, 100, 70)]


def _proxy(mesh: trimesh.Trimesh, faces: int = 6000) -> trimesh.Trimesh:
    m = trimesh.Trimesh(mesh.vertices, mesh.faces, process=True)  # sin UV: une costuras
    if len(m.faces) > faces:
        import fast_simplification

        v, f = fast_simplification.simplify(np.asarray(m.vertices, np.float32), np.asarray(m.faces),
                                            target_reduction=1 - faces / len(m.faces))
        m = trimesh.Trimesh(v, f, process=True)
    return m


def _affinity(m: trimesh.Trimesh, concave_weight: float = 1.0, convex_weight: float = 0.1, delta: float = 0.3):
    import scipy.sparse as sp

    adj = m.face_adjacency
    ang = m.face_adjacency_angles  # 0 = plano
    convex = m.face_adjacency_convex
    d_ang = np.where(convex, convex_weight, concave_weight) * (1 - np.cos(ang))
    c = m.triangles_center
    d_geo = np.linalg.norm(c[adj[:, 0]] - c[adj[:, 1]], axis=1)
    dist = delta * d_geo / max(d_geo.mean(), 1e-12) + (1 - delta) * d_ang / max(d_ang.mean(), 1e-12)
    w = np.exp(-dist / max(dist.mean(), 1e-12))
    n = len(m.faces)
    W = sp.coo_matrix((np.r_[w, w], (np.r_[adj[:, 0], adj[:, 1]], np.r_[adj[:, 1], adj[:, 0]])), shape=(n, n)).tocsr()
    return W


def _spectral(W, k_max: int):
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh

    deg = np.asarray(W.sum(1)).ravel() + 1e-9
    Dm = sp.diags(1 / np.sqrt(deg))
    L = sp.identity(W.shape[0]) - Dm @ W @ Dm
    k = min(k_max + 1, W.shape[0] - 2)
    vals, vecs = eigsh(L.tocsc(), k=k, sigma=-1e-3, which="LM")
    order = np.argsort(vals)
    return vals[order], vecs[:, order]


def _kmeans(X: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    from scipy.cluster.vq import kmeans2

    best, best_inertia = None, np.inf
    for s in range(6):
        cent, lab = kmeans2(X, k, minit="++", seed=seed + s)
        inertia = ((X - cent[lab]) ** 2).sum()
        if inertia < best_inertia and len(np.unique(lab)) == k:
            best, best_inertia = lab, inertia
    return best if best is not None else lab


def _clean_labels(m: trimesh.Trimesh, labels: np.ndarray, min_share: float) -> np.ndarray:
    """Cada parte en una sola pieza; trozos pequeños se unen a la parte vecina con la que más borde comparten."""
    from scipy.sparse.csgraph import connected_components
    import scipy.sparse as sp

    adj = m.face_adjacency
    n = len(m.faces)
    area = m.area_faces
    total = area.sum()
    for _ in range(4):
        same = labels[adj[:, 0]] == labels[adj[:, 1]]
        a = adj[same]
        G = sp.coo_matrix((np.ones(len(a)), (a[:, 0], a[:, 1])), shape=(n, n))
        ncomp, comp = connected_components(G, directed=False)
        comp_area = np.bincount(comp, weights=area, minlength=ncomp)
        # la pieza más grande de cada etiqueta se queda; las demás chicas se reasignan
        keep = {}
        for c in np.argsort(-comp_area):
            lab = labels[np.argmax(comp == c)]
            keep.setdefault(lab, c)
        changed = False
        for c in range(ncomp):
            lab = labels[np.argmax(comp == c)]
            if keep.get(lab) == c and comp_area[c] >= min_share * total:
                continue
            faces = np.nonzero(comp == c)[0]
            fs = set(faces.tolist())
            border = adj[np.isin(adj[:, 0], faces) ^ np.isin(adj[:, 1], faces)]
            if not len(border):
                continue
            other = np.where(np.isin(border[:, 0], faces), border[:, 1], border[:, 0])
            other = other[[o not in fs for o in other]]
            if not len(other):
                continue
            target = np.bincount(labels[other]).argmax()
            if target != lab:
                labels[faces] = target
                changed = True
        if not changed:
            break
    # renumerar 0..k-1, de mayor a menor área
    uniq = np.unique(labels)
    areas = [area[labels == u].sum() for u in uniq]
    remap = {u: i for i, u in enumerate(uniq[np.argsort(areas)[::-1]])}
    return np.array([remap[x] for x in labels])


def _refine(m: trimesh.Trimesh, labels: np.ndarray, W, rings: int = 10) -> np.ndarray:
    """Mueve cada frontera entre dos partes al corte más barato cercano (corte mínimo en una franja):
    así sigue el pliegue cóncavo real en vez de una línea suave."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import maximum_flow

    adj = m.face_adjacency
    n = len(m.faces)
    A = sp.coo_matrix((np.ones(len(adj)), (adj[:, 0], adj[:, 1])), shape=(n, n))
    A = (A + A.T).tocsr()
    labels = labels.copy()
    k = labels.max() + 1
    for a in range(k):
        for b in range(a + 1, k):
            border = adj[((labels[adj[:, 0]] == a) & (labels[adj[:, 1]] == b)) |
                         ((labels[adj[:, 0]] == b) & (labels[adj[:, 1]] == a))]
            if not len(border):
                continue
            band = np.zeros(n, bool)
            band[border.ravel()] = True
            for _ in range(rings):
                band |= (A @ band.astype(np.float32)) > 0
            band &= (labels == a) | (labels == b)
            # nodos: franja + vecinos fijos; fuente = a fuera de la franja, sumidero = b fuera
            ring = ((A @ band.astype(np.float32)) > 0) & ~band
            src = ring & (labels == a)
            snk = ring & (labels == b)
            if not src.any() or not snk.any():
                continue
            nodes = np.nonzero(band | src | snk)[0]
            pos = -np.ones(n, int)
            pos[nodes] = np.arange(len(nodes))
            S, T = len(nodes), len(nodes) + 1
            sub = W[nodes][:, nodes].tocoo()
            cap = np.maximum(1, (sub.data / max(sub.data.max(), 1e-12) * 10000).astype(np.int32))
            big = np.int32(1 << 28)
            rows = np.r_[sub.row, np.full(src.sum(), S), pos[snk]]
            cols = np.r_[sub.col, pos[src], np.full(snk.sum(), T)]
            caps = np.r_[cap, np.full(src.sum(), big), np.full(snk.sum(), big)].astype(np.int32)
            G = sp.csr_matrix((caps, (rows, cols)), shape=(len(nodes) + 2, len(nodes) + 2))
            flow = maximum_flow(G, S, T)
            R = (G - flow.flow).tocsr()
            R.data[R.data <= 0] = 0
            R.eliminate_zeros()
            seen = np.zeros(len(nodes) + 2, bool)
            stack = [S]
            seen[S] = True
            while stack:
                u = stack.pop()
                for v in R.indices[R.indptr[u]:R.indptr[u + 1]]:
                    if not seen[v]:
                        seen[v] = True
                        stack.append(v)
            inb = np.nonzero(band)[0]
            labels[inb] = np.where(seen[pos[inb]], a, b)
    return labels


def segment(mesh: trimesh.Trimesh, parts: int = 0, max_parts: int = 8, min_share: float = 0.01,
            concavity: float = 1.0) -> np.ndarray:
    """Etiqueta de parte para cada cara de `mesh`. parts=0: automático."""
    proxy = _proxy(mesh)
    # Piezas ya sueltas: se segmenta cada una por separado.
    comps = trimesh.graph.connected_component_labels(proxy.face_adjacency, node_count=len(proxy.faces))
    area = proxy.area_faces
    labels = np.zeros(len(proxy.faces), int)
    next_label = 0
    n_comp = comps.max() + 1
    big = [c for c in range(n_comp) if area[comps == c].sum() >= min_share * area.sum()]
    budget = parts or max_parts
    for c in sorted(big, key=lambda c: -area[comps == c].sum()):
        idx = np.nonzero(comps == c)[0]
        sub = proxy.submesh([idx], append=True)
        want = 1
        if len(idx) > 50 and budget - next_label > 1:
            W = _affinity(sub, concave_weight=concavity)
            kmax = min(max_parts, budget - next_label - (len(big) - 1 - big.index(c)))
            if kmax >= 2:
                vals, vecs = _spectral(W, kmax)
                if parts:
                    want = max(1, parts - (len(big) - 1)) if len(big) > 1 else parts
                    want = min(want, kmax)
                else:
                    # Partes "naturales": valores propios casi 0 seguidos de un salto grande. Un pliegue
                    # cóncavo marcado casi desconecta el grafo y su valor propio queda pegado a 0.
                    v = vals[: kmax + 1]
                    ratio = v[2:] / np.maximum(v[1:-1], v[-1] * 1e-6)
                    i = int(np.argmax(ratio)) if len(ratio) else 0
                    want = i + 2 if len(ratio) and ratio[i] > 4.0 else 1
                if want > 1:
                    X = vecs[:, 1:want]
                    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
                    lab = _kmeans(X, want)
                    lab = _refine(sub, lab, W)
                    labels[idx] = next_label + lab
                    next_label += want
                    continue
        labels[idx] = next_label
        next_label += 1
    small = np.isin(comps, [c for c in range(n_comp) if c not in big])
    if small.any():  # trozos diminutos sueltos: a la parte más cercana
        from scipy.spatial import cKDTree

        ok = ~small
        tree = cKDTree(proxy.triangles_center[ok])
        labels[small] = labels[ok][tree.query(proxy.triangles_center[small])[1]]
    labels = _clean_labels(proxy, labels, min_share)
    # a las caras del modelo completo
    from scipy.spatial import cKDTree

    tree = cKDTree(proxy.triangles_center)
    return labels[tree.query(mesh.triangles_center)[1]]


def split(mesh: trimesh.Trimesh, labels: np.ndarray) -> list[trimesh.Trimesh]:
    out = []
    for k in range(labels.max() + 1):
        idx = np.nonzero(labels == k)[0]
        if len(idx):
            out.append(mesh.submesh([idx], append=True))
    return out


def preview(parts: list[trimesh.Trimesh]) -> trimesh.Scene:
    """Cada parte de un color, para verlas en el visor."""
    sc = trimesh.Scene()
    for i, p in enumerate(parts):
        q = trimesh.Trimesh(p.vertices, p.faces, process=False)
        col = PALETTE[i % len(PALETTE)]
        mat = trimesh.visual.material.PBRMaterial(name=f"Parte_{i + 1}", baseColorFactor=(*col, 255),
                                                  metallicFactor=0.0, roughnessFactor=0.7)
        q.visual = trimesh.visual.TextureVisuals(material=mat)
        sc.add_geometry(q, node_name=f"Parte_{i + 1}", geom_name=f"Parte_{i + 1}")
    return sc
