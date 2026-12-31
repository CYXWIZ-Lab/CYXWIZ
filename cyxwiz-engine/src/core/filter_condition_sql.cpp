#include "filter_condition_sql.h"

#include "nan_as_null_sql.h"
#include "sql_identifier.h"

#include <arrow/api.h>

#include <utility>

namespace cyxwiz {

namespace {

bool IsNumber(const arrow::DataType& type) {
    return arrow::is_integer(type.id()) || type.id() == arrow::Type::FLOAT || type.id() == arrow::Type::DOUBLE;
}

bool IsText(const arrow::DataType& type) {
    return type.id() == arrow::Type::STRING || type.id() == arrow::Type::LARGE_STRING;
}

// A quoted column with NaN read as missing: only these two types hold one.
std::string NumberSql(const std::string& quoted, const arrow::DataType& type) {
    return type.id() == arrow::Type::FLOAT || type.id() == arrow::Type::DOUBLE ? NanAsNullSql(quoted) : quoted;
}

std::string TextSql(const std::string& value) {
    std::string quoted = "'";
    for (const char c : value) quoted += c == '\'' ? std::string("''") : std::string(1, c);
    return quoted + "'";
}

class Parser {
public:
    Parser(const arrow::Schema& schema, const std::vector<FilterConditionToken>& tokens) : schema_(schema), tokens_(tokens) {}

    bool Parse(std::string& expression, std::string& error) {
        if (!ParseExpression(expression, error)) return false;
        if (Peek().kind == FilterConditionTokenKind::End) return true;
        error = "FilterRows: unexpected token '" + Peek().value + "'";
        return false;
    }

private:
    using Kind = FilterConditionTokenKind;

    bool ParseExpression(std::string& expression, std::string& error) {
        if (!ParseTerm(expression, error)) return false;
        while (Peek().kind == Kind::Or) {
            Consume();
            std::string rhs;
            if (!ParseTerm(rhs, error)) return false;
            expression = "(" + expression + " OR " + rhs + ")";
        }
        return true;
    }

    bool ParseTerm(std::string& expression, std::string& error) {
        if (!ParseFactor(expression, error)) return false;
        while (Peek().kind == Kind::And) {
            Consume();
            std::string rhs;
            if (!ParseFactor(rhs, error)) return false;
            expression = "(" + expression + " AND " + rhs + ")";
        }
        return true;
    }

    bool ParseFactor(std::string& expression, std::string& error) {
        if (Peek().kind != Kind::LeftParen) return ParseComparison(expression, error);
        Consume();
        if (!ParseExpression(expression, error)) return false;
        if (Peek().kind != Kind::RightParen) {
            error = "FilterRows: expected ')'";
            return false;
        }
        Consume();
        expression = "(" + expression + ")";
        return true;
    }

    bool ParseComparison(std::string& expression, std::string& error) {
        if (Peek().kind != Kind::Identifier) {
            error = "FilterRows: expected a column name";
            return false;
        }
        const std::string column = Consume().value;
        const int column_index = schema_.GetFieldIndex(column);
        if (column_index < 0) {
            error = "FilterRows: column '" + column + "' not found";
            return false;
        }
        const arrow::DataType& type = *schema_.field(column_index)->type();
        const std::string name = QuoteSqlIdentifier(column);

        if (Peek().kind == Kind::Is) {
            // column IS [NOT] EMPTY: missing, and for text also ''.
            Consume();
            const bool negated = Peek().kind == Kind::Not;
            if (negated) Consume();
            if (Peek().kind != Kind::Empty) {
                error = "FilterRows: expected EMPTY after IS for column '" + column + "'";
                return false;
            }
            Consume();
            // A number column's NaN is empty too, as training counts it.
            const std::string value = NumberSql(name, type);
            if (negated)
                expression = IsText(type) ? "(" + name + " IS NOT NULL AND " + name + " <> '')" : value + " IS NOT NULL";
            else
                expression = IsText(type) ? "(" + name + " IS NULL OR " + name + " = '')" : value + " IS NULL";
            return true;
        }
        if (Peek().kind == Kind::In || Peek().kind == Kind::Not) return ParseList(column, name, type, expression, error);
        if (Peek().kind != Kind::ComparisonOperator) {
            error = "FilterRows: expected a comparison operator after column '" + column + "'";
            return false;
        }
        const std::string op = Consume().value;

        if (type.id() == arrow::Type::BOOL) {
            if (op != "=" && op != "!=" && op != "<>") {
                error = "FilterRows: boolean column '" + column + "' only supports equality comparisons (=, !=, <>)";
                return false;
            }
            if (Peek().kind != Kind::BooleanLiteral) {
                error = "FilterRows: boolean column '" + column + "' requires an unquoted true or false literal";
                return false;
            }
            expression = name + " " + op + " " + Consume().value;
            return true;
        }

        if (IsNumber(type)) {
            if (Peek().kind != Kind::NumericLiteral) {
                error = "FilterRows: column '" + column + "' requires a numeric literal";
                return false;
            }
            // DuckDB orders NaN above finite values. Keep missing numbers
            // out of comparisons, just as for null cells and IS EMPTY.
            expression = NumberSql(name, type) + " " + op + " " + Consume().value;
            return true;
        }

        if (IsText(type)) {
            if (op != "=" && op != "!=" && op != "<>") {
                error = "FilterRows: string column '" + column + "' only supports equality comparisons";
                return false;
            }
            if (Peek().kind != Kind::StringLiteral) {
                error = "FilterRows: column '" + column + "' requires a quoted string literal";
                return false;
            }
            expression = name + " " + op + " " + TextSql(Consume().value);
            return true;
        }

        error = "FilterRows: column '" + column + "' has unsupported type " + type.ToString();
        return false;
    }

    // column [NOT] IN (literal, literal, ...)
    bool ParseList(const std::string& column, const std::string& name, const arrow::DataType& type,
                   std::string& expression, std::string& error) {
        const bool none = Peek().kind == Kind::Not;
        if (none) Consume();
        if (Peek().kind != Kind::In) {
            error = "FilterRows: expected IN after NOT for column '" + column + "'";
            return false;
        }
        Consume();
        const bool number = IsNumber(type);
        if (!number && !IsText(type)) {
            error = "FilterRows: column '" + column + "' holds neither texts nor numbers, so it has no list of values";
            return false;
        }
        if (Peek().kind != Kind::LeftParen) {
            error = "FilterRows: expected '(' after IN for column '" + column + "'";
            return false;
        }
        expression = (number ? NumberSql(name, type) : name) + (none ? " NOT IN " : " IN ");
        const char* before = "(";
        do {
            Consume();  // the bracket or the comma
            if (Peek().kind != (number ? Kind::NumericLiteral : Kind::StringLiteral)) {
                error = "FilterRows: column '" + column + "' needs a list of " +
                        (number ? "numbers" : "quoted texts") + " after IN";
                return false;
            }
            const std::string& value = Consume().value;
            expression += before + (number ? value : TextSql(value));
            before = ", ";
        } while (Peek().kind == Kind::Comma);
        if (Peek().kind != Kind::RightParen) {
            error = "FilterRows: expected ')'";
            return false;
        }
        Consume();
        expression += ")";
        return true;
    }

    const FilterConditionToken& Peek() const { return tokens_[index_]; }
    const FilterConditionToken& Consume() { return tokens_[index_++]; }

    const arrow::Schema& schema_;
    const std::vector<FilterConditionToken>& tokens_;
    size_t index_ = 0;
};

}  // namespace

bool FilterConditionSql(const arrow::Schema& schema, const std::string& condition, std::string& expression,
                        std::string& error, std::vector<FilterConditionToken>* tokens) {
    std::vector<FilterConditionToken> read;
    if (!TokenizeFilterCondition(condition, read, error) || !Parser(schema, read).Parse(expression, error)) return false;
    if (tokens) *tokens = std::move(read);
    return true;
}

}  // namespace cyxwiz
