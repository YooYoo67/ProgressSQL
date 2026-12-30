package com.example.rotfeedback.analysis;

import net.sf.jsqlparser.expression.Expression;
import net.sf.jsqlparser.expression.operators.relational.ExistsExpression;
import net.sf.jsqlparser.statement.Statement;
import net.sf.jsqlparser.statement.select.FromItem;
import net.sf.jsqlparser.statement.select.Join;
import net.sf.jsqlparser.statement.select.ParenthesisFromItem;
import net.sf.jsqlparser.statement.select.PlainSelect;
import net.sf.jsqlparser.statement.select.Select;
import net.sf.jsqlparser.statement.select.SelectBody;
import net.sf.jsqlparser.statement.select.SelectExpressionItem;
import net.sf.jsqlparser.statement.select.SelectItem;
import net.sf.jsqlparser.statement.select.SetOperation;
import net.sf.jsqlparser.statement.select.SetOperationList;
import net.sf.jsqlparser.statement.select.SubJoin;
import net.sf.jsqlparser.statement.select.SubSelect;
import net.sf.jsqlparser.statement.select.WithItem;

import java.lang.reflect.Array;
import java.lang.reflect.Field;
import java.lang.reflect.Modifier;
import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Builds a recursive profile tree from SQL AST.
 */
public final class SqlProfileTreeBuilder {

    private SqlProfileTreeBuilder() {}

    public static SqlProfileTree build(Statement stmt) {
        if (!(stmt instanceof Select select)) {
            return SqlProfileTree.emptyRoot();
        }
        List<SqlProfileTree> children = new ArrayList<>();
        if (select.getWithItemsList() != null) {
            for (WithItem wi : select.getWithItemsList()) {
                List<SqlProfileTree> cteChildren = new ArrayList<>();
                SqlProfileTree inner =
                        wi.getSubSelect() == null ? null : fromSelectBody(wi.getSubSelect().getSelectBody());
                if (inner != null) {
                    cteChildren.add(inner);
                }
                children.add(
                        new SqlProfileTree(
                                "CTE",
                                SqlStructureProfile.empty(),
                                cteChildren,
                                wi.getName(),
                                null));
            }
        }
        SqlProfileTree main = fromSelectBody(select.getSelectBody());
        if (main != null) {
            children.add(main);
        }
        return new SqlProfileTree("ROOT", SqlStructureProfile.empty(), children, null, null);
    }

    private static SqlProfileTree fromSelectBody(SelectBody body) {
        if (body == null) {
            return null;
        }
        if (body instanceof PlainSelect ps) {
            return fromPlainSelect(ps);
        }
        if (body instanceof SetOperationList sol) {
            List<SqlProfileTree> children = new ArrayList<>();
            if (sol.getSelects() != null) {
                for (SelectBody b : sol.getSelects()) {
                    SqlProfileTree child = fromSelectBody(b);
                    if (child != null) {
                        children.add(child);
                    }
                }
            }
            String setOp = "set_op";
            if (sol.getOperations() != null && !sol.getOperations().isEmpty()) {
                SetOperation op = sol.getOperations().get(0);
                setOp = op.toString().toLowerCase(Locale.ROOT).replaceAll("\\s+", "_");
            }
            return new SqlProfileTree("SET_OP", SqlStructureProfile.empty(), children, null, setOp);
        }
        return new SqlProfileTree("SELECT_BODY", SqlStructureProfile.empty(), List.of(), null, null);
    }

    private static SqlProfileTree fromPlainSelect(PlainSelect ps) {
        List<SqlProfileTree> children = new ArrayList<>();
        collectFromItemSubqueries(ps.getFromItem(), children);
        if (ps.getJoins() != null) {
            for (Join j : ps.getJoins()) {
                collectFromItemSubqueries(j.getRightItem(), children);
                collectExpressionSubqueries(j.getOnExpression(), children);
            }
        }
        collectExpressionSubqueries(ps.getWhere(), children);
        collectExpressionSubqueries(ps.getHaving(), children);
        if (ps.getSelectItems() != null) {
            for (SelectItem item : ps.getSelectItems()) {
                if (item instanceof SelectExpressionItem sei) {
                    collectExpressionSubqueries(sei.getExpression(), children);
                }
            }
        }
        return new SqlProfileTree("SELECT", SqlStructureExtractor.extract(ps), children, null, null);
    }

    @SuppressWarnings("rawtypes")
    private static void collectFromItemSubqueries(FromItem item, List<SqlProfileTree> out) {
        if (item == null) {
            return;
        }
        if (item instanceof SubSelect sub) {
            SqlProfileTree inner = fromSelectBody(sub.getSelectBody());
            if (inner != null) {
                out.add(new SqlProfileTree("SUBQUERY", SqlStructureProfile.empty(), List.of(inner), null, null));
            }
            return;
        }
        if (item instanceof ParenthesisFromItem pfi) {
            collectFromItemSubqueries(pfi.getFromItem(), out);
            return;
        }
        if (item instanceof SubJoin sj) {
            collectFromItemSubqueries(sj.getLeft(), out);
            List joins = sj.getJoinList();
            if (joins != null) {
                for (Object o : joins) {
                    if (o instanceof Join join) {
                        collectFromItemSubqueries(join.getRightItem(), out);
                    }
                }
            }
        }
    }

    private static void collectExpressionSubqueries(Expression expr, List<SqlProfileTree> out) {
        if (expr == null) {
            return;
        }
        Set<Object> visited = Collections.newSetFromMap(new IdentityHashMap<>());
        traverseForSubquery(expr, out, visited);
    }

    private static void traverseForSubquery(Object node, List<SqlProfileTree> out, Set<Object> visited) {
        if (node == null || visited.contains(node)) {
            return;
        }
        visited.add(node);

        if (node instanceof SubSelect sub) {
            SqlProfileTree inner = fromSelectBody(sub.getSelectBody());
            if (inner != null) {
                out.add(new SqlProfileTree("SUBQUERY", SqlStructureProfile.empty(), List.of(inner), null, null));
            }
            return;
        }
        if (node instanceof ExistsExpression ex) {
            traverseForSubquery(ex.getRightExpression(), out, visited);
            return;
        }
        if (node instanceof Iterable<?> it) {
            for (Object child : it) {
                traverseForSubquery(child, out, visited);
            }
            return;
        }
        if (node instanceof Map<?, ?> map) {
            for (Object child : map.values()) {
                traverseForSubquery(child, out, visited);
            }
            return;
        }
        if (node.getClass().isArray()) {
            int n = Array.getLength(node);
            for (int i = 0; i < n; i++) {
                traverseForSubquery(Array.get(node, i), out, visited);
            }
            return;
        }
        if (isLeafNode(node)) {
            return;
        }
        for (Field f : allFields(node.getClass())) {
            if (Modifier.isStatic(f.getModifiers())) {
                continue;
            }
            try {
                f.setAccessible(true);
                Object child = f.get(node);
                if (child != null) {
                    traverseForSubquery(child, out, visited);
                }
            } catch (IllegalAccessException | RuntimeException ignored) {
                // Best-effort traversal: skip inaccessible parser internals.
            }
        }
    }

    private static boolean isLeafNode(Object node) {
        Class<?> c = node.getClass();
        return c.isPrimitive()
                || node instanceof String
                || node instanceof Number
                || node instanceof Boolean
                || node instanceof Character
                || c.isEnum();
    }

    private static List<Field> allFields(Class<?> type) {
        List<Field> out = new ArrayList<>();
        Class<?> c = type;
        while (c != null && c != Object.class) {
            for (Field f : c.getDeclaredFields()) {
                out.add(f);
            }
            c = c.getSuperclass();
        }
        return out;
    }
}
